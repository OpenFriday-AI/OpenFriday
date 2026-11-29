"""
Tests for Guide 05 Sections 2.2 & 3.2 — EpisodicMemory wiring in
SubAgentRunner and FridayAgentLoop:
- Retrieved recipes appear ONLY in Turn-1 <|im_start|>user (NEVER <|im_start|>system).
- <|im_start|>system and Turn-1 <|im_start|>user stay byte-for-byte identical across
  Turn 1 (Desktop), Turn 2 (Firefox), and Turn 3 (Spotify), even if memory changes.
- FridayAgentLoop.run_planned() records a recipe ONLY when:
  active_memory is not None, verification_report.passed is True,
  status == "complete", and final_audit["integrity"] == "clean".
- Never records on unverified runs, verification_failed, step failure, or dirty integrity.
- Memory exceptions (retrieve / record_success) never crash task execution.
- episodic_memory=None preserves 100% backward compatibility.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_harness import (
    ActionParser,
    DeterministicAuditor,
    EnvironmentSnapshot,
    FridayAgentLoop,
    FridayComputer,
    HermesPromptBuilder,
    PlanStep,
    SafetyPolicy,
    SharedBlackboard,
    SubAgentRegistry,
    SubAgentRunner,
)


def _extract_block(prompt: str, role: str, occurrence: int = 0) -> str:
    """Extracts the Nth `<|im_start|>{role}...<|im_end|>` block verbatim."""
    marker = f"<|im_start|>{role}\n"
    idx = -1
    start = 0
    for _ in range(occurrence + 1):
        idx = prompt.find(marker, start)
        if idx == -1:
            raise AssertionError(f"Block {role!r} occurrence {occurrence} not found in prompt")
        start = idx + len(marker)
    end = prompt.find("<|im_end|>", idx)
    if end == -1:
        raise AssertionError(f"Unclosed block {role!r} at index {idx}")
    return prompt[idx : end + len("<|im_end|>")]


class _ScriptedInference:
    def __init__(self, responses: List[str], on_call=None) -> None:
        self.responses = list(responses)
        self.calls: List[str] = []
        self.on_call = on_call

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        call_idx = len(self.calls)
        self.calls.append(prompt)
        if self.on_call is not None:
            self.on_call(call_idx, prompt)
        text = self.responses.pop(0) if self.responses else "Done."
        return {"text": text}


class _FakeEpisodicMemory:
    """Duck-typed EpisodicMemory test double matching the Guide 05 contract."""

    def __init__(
        self,
        formatted_hint: str = (
            "Verified Past Patterns (for reference, adapt exact values from Step Instruction):\n"
            "- Append row & sum CSV -> update_spreadsheet(path=<CSV_PATH>, append_rows=<ROWS>, sum_column=<COL>)"
        ),
        *,
        mutate_on_subsequent_retrieve: bool = False,
        raise_on_retrieve: Optional[Exception] = None,
        raise_on_record: Optional[Exception] = None,
    ) -> None:
        self.formatted_hint = formatted_hint
        self.mutate_on_subsequent_retrieve = mutate_on_subsequent_retrieve
        self.raise_on_retrieve = raise_on_retrieve
        self.raise_on_record = raise_on_record
        self.retrieve_calls: List[Dict[str, Any]] = []
        self.format_calls: List[Dict[str, Any]] = []
        self.record_calls: List[Dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        capability: Optional[str] = None,
        *,
        top_k: int = 2,
        min_score: float = 0.35,
    ) -> List[Dict[str, Any]]:
        self.retrieve_calls.append({
            "query": query,
            "capability": capability,
            "top_k": top_k,
            "min_score": min_score,
        })
        if self.raise_on_retrieve is not None:
            raise self.raise_on_retrieve
        if not self.formatted_hint:
            return []
        suffix = f" [call {len(self.retrieve_calls)}]" if self.mutate_on_subsequent_retrieve else ""
        return [{"recipe_id": f"r{len(self.retrieve_calls)}", "text": self.formatted_hint + suffix}]

    def format_for_prompt(self, recipes: Sequence[Any], max_chars: int = 450) -> str:
        self.format_calls.append({"recipes": list(recipes), "max_chars": max_chars})
        if not recipes:
            return ""
        first = recipes[0]
        if isinstance(first, dict) and "text" in first:
            return str(first["text"])[:max_chars]
        return self.formatted_hint[:max_chars]

    def record_success(
        self,
        objective: str,
        capability: str,
        tool_history: Sequence[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        self.record_calls.append({
            "objective": objective,
            "capability": capability,
            "tool_history": list(tool_history),
        })
        if self.raise_on_record is not None:
            raise self.raise_on_record
        return {"recipe_id": "rec_1", "objective": objective, "capability": capability}


class TestSubAgentEpisodicMemoryWiring(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.policy = SafetyPolicy()
        self.computer = FridayComputer(
            storage_root=str(self.root / "storage"),
            safety_policy=self.policy,
            headless=True,
        )
        self.parser = ActionParser(self.computer, safety_policy=self.policy, workspace_root=self.root)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.registry = SubAgentRegistry()
        self.builder = HermesPromptBuilder()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_retrieved_recipes_in_turn1_user_only_and_byte_identical_across_turns(self) -> None:
        csv_path = self.root / "budget.csv"
        csv_path.write_text("Item,Cost\nDesk,100\n", encoding="utf-8")

        hint = (
            "Verified Past Patterns (for reference, adapt exact values from Step Instruction):\n"
            "- Append row & sum CSV -> update_spreadsheet(path=<CSV_PATH>, append_rows=<ROWS>, sum_column=<COL>)"
        )
        fake_mem = _FakeEpisodicMemory(formatted_hint=hint, mutate_on_subsequent_retrieve=True)
        runner = SubAgentRunner(
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.builder,
            policy=self.policy,
            registry=self.registry,
            workspace_root=self.root,
            top_k_tools=6,
            episodic_memory=fake_mem,
        )

        spec = self.registry.get("documents")
        step = PlanStep(
            id="step_mem_kv",
            index=0,
            title="Update budget spreadsheet",
            description=f"Read {csv_path}, append row Chair,250, and sum Cost",
            subagent_role="documents",
            subagent_name="DocWriter",
            domain="spreadsheet",
            allowed_tools=list(spec.allowed_tools),
        )
        bb = SharedBlackboard(objective=step.description, workspace_root=str(self.root))
        env = EnvironmentSnapshot(work_dir=str(self.root), active_window="Desktop")

        def _mutate_window(call_idx: int, _prompt: str) -> None:
            if call_idx == 0:
                env.active_window = "Firefox"
            elif call_idx == 1:
                env.active_window = "Spotify"

        inf = _ScriptedInference(
            [
                f"<tool_call><function=read_spreadsheet><parameter=path>{csv_path}</parameter></function></tool_call>",
                (
                    f"<tool_call><function=update_spreadsheet><parameter=path>{csv_path}</parameter>"
                    "<parameter=append_rows>Chair, 250</parameter>"
                    "<parameter=sum_column>Cost</parameter></function></tool_call>"
                ),
                "Updated budget.csv with Chair and Cost total.",
            ],
            on_call=_mutate_window,
        )

        res = runner.execute_step(
            step,
            task_id="task-mem-kv",
            blackboard=bb,
            inference_fn=inf,
            env_snapshot=env,
        )
        self.assertEqual(res.status, "done", res.summary)
        self.assertEqual(len(inf.calls), 3)

        # Memory retrieved ONCE before Turn 1 with query + capability + top_k=2
        self.assertEqual(len(fake_mem.retrieve_calls), 1)
        self.assertEqual(fake_mem.retrieve_calls[0]["query"], f"{step.title} {step.description}")
        self.assertEqual(fake_mem.retrieve_calls[0]["capability"], spec.role)
        self.assertEqual(fake_mem.retrieve_calls[0]["top_k"], 2)

        p1, p2, p3 = inf.calls[0], inf.calls[1], inf.calls[2]
        sys1, sys2, sys3 = _extract_block(p1, "system"), _extract_block(p2, "system"), _extract_block(p3, "system")
        usr1, usr2, usr3 = _extract_block(p1, "user", 0), _extract_block(p2, "user", 0), _extract_block(p3, "user", 0)

        # 1. Recipes MUST NOT appear in <|im_start|>system
        self.assertNotIn("Verified Past Patterns", sys1)
        self.assertNotIn("Verified Past Patterns", sys2)
        self.assertNotIn("Verified Past Patterns", sys3)

        # 2. Recipes MUST appear in Turn-1 <|im_start|>user
        self.assertIn("Verified Past Patterns", usr1)
        self.assertIn("update_spreadsheet(path=<CSV_PATH>", usr1)
        self.assertIn("Active Window: Desktop<|im_end|>", usr1)

        # 3. Byte-for-byte identical <|im_start|>system AND Turn-1 <|im_start|>user across Turn 1, 2, 3
        self.assertEqual(sys1.encode("utf-8"), sys2.encode("utf-8"))
        self.assertEqual(sys2.encode("utf-8"), sys3.encode("utf-8"))
        self.assertEqual(usr1.encode("utf-8"), usr2.encode("utf-8"))
        self.assertEqual(usr2.encode("utf-8"), usr3.encode("utf-8"))

        # Full prefix up to end of Turn-1 user is byte-identical across all 3 turns
        prefix1 = f"{sys1}\n{usr1}"
        self.assertTrue(p1.startswith(prefix1))
        self.assertTrue(p2.startswith(prefix1))
        self.assertTrue(p3.startswith(prefix1))

        # Live Active Window: Firefox still appears in Turn 2 tool block
        self.assertIn("Active Window: Firefox", _extract_block(p2, "tool", 0))

    def test_memory_hint_strips_emojis_and_redacts_secrets(self) -> None:
        fake_mem = _FakeEpisodicMemory(
            formatted_hint="Verified Past Patterns 🚀:\n- Use key sk-secret1234567890abcdef cleanly"
        )
        runner = SubAgentRunner(
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.builder,
            policy=self.policy,
            registry=self.registry,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )
        spec = self.registry.get("files")
        step = PlanStep(
            id="step_sec",
            index=0,
            title="List files",
            description=f"List files in {self.root}",
            subagent_role="files",
            subagent_name="FileOps",
            domain="files",
            allowed_tools=list(spec.allowed_tools),
        )
        bb = SharedBlackboard(objective=step.description, workspace_root=str(self.root))
        env = EnvironmentSnapshot(work_dir=str(self.root), active_window="Desktop")

        prompt = runner._build_step_prompt(
            step=step,
            spec=spec,
            blackboard=bb,
            env=env,
            step_dialogue=[],
            observation=None,
            prefill_thought=False,
        )
        sys_block = _extract_block(prompt, "system")
        usr_block = _extract_block(prompt, "user", 0)
        self.assertNotIn("Verified Past Patterns", sys_block)
        self.assertIn("Verified Past Patterns", usr_block)
        self.assertNotIn("🚀", usr_block)
        self.assertNotIn("sk-secret1234567890abcdef", usr_block)
        self.assertIn("[REDACTED_KEY]", usr_block)

    def test_memory_retrieve_exception_does_not_break_execution(self) -> None:
        fake_mem = _FakeEpisodicMemory(raise_on_retrieve=sqlite3.OperationalError("database is locked"))
        runner = SubAgentRunner(
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.builder,
            policy=self.policy,
            registry=self.registry,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )
        target_dir = self.root / "safe_folder"
        spec = self.registry.get("files")
        step = PlanStep(
            id="step_err",
            index=0,
            title="Create folder",
            description=f"Create folder {target_dir}",
            subagent_role="files",
            subagent_name="FileOps",
            domain="files",
            allowed_tools=list(spec.allowed_tools),
        )
        bb = SharedBlackboard(objective=step.description, workspace_root=str(self.root))
        env = EnvironmentSnapshot(work_dir=str(self.root), active_window="Desktop")
        inf = _ScriptedInference([
            f"<tool_call><function=create_folder><parameter=path>{target_dir}</parameter></function></tool_call>",
            "Folder created.",
        ])
        res = runner.execute_step(
            step,
            task_id="task-mem-err",
            blackboard=bb,
            inference_fn=inf,
            env_snapshot=env,
        )
        self.assertEqual(res.status, "done", res.summary)
        self.assertTrue(target_dir.is_dir())
        self.assertNotIn("Verified Past Patterns", inf.calls[0])

    def test_episodic_memory_none_leaves_behavior_unchanged(self) -> None:
        runner = SubAgentRunner(
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.builder,
            policy=self.policy,
            registry=self.registry,
            workspace_root=self.root,
        )
        self.assertIsNone(runner.episodic_memory)
        spec = self.registry.get("files")
        step = PlanStep(
            id="step_none",
            index=0,
            title="List workspace",
            description=f"List files in {self.root}",
            subagent_role="files",
            subagent_name="FileOps",
            domain="files",
            allowed_tools=list(spec.allowed_tools),
        )
        bb = SharedBlackboard(objective=step.description, workspace_root=str(self.root))
        env = EnvironmentSnapshot(work_dir=str(self.root), active_window="Desktop")
        p1 = runner._build_step_prompt(
            step=step,
            spec=spec,
            blackboard=bb,
            env=env,
            step_dialogue=[],
            observation=None,
            prefill_thought=False,
        )
        self.assertNotIn("Verified Past Patterns", p1)


class TestAgentLoopEpisodicMemoryRecording(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.policy = SafetyPolicy()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_budget_csv(self) -> Path:
        csv_path = self.root / "budget.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Item", "Category", "Amount"])
            writer.writerow(["Hosting", "Infra", "120"])
        return csv_path

    def _make_budget_plan_and_replies(self, csv_path: Path, *, perform_update: bool = True) -> List[str]:
        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Update budget.csv",
                    "description": f"Update {csv_path} by appending row ['Chair', 'Office', 250] and summing Amount",
                    "role": "documents",
                    "verification": f"Verify {csv_path} contains Chair row and Total sum row",
                }
            ]
        })
        if perform_update:
            rows_json = json.dumps([["Chair", "Office", 250]])
            return [
                plan_json,
                (
                    "<tool_call><function=update_spreadsheet>"
                    f"<parameter=path>{csv_path}</parameter>"
                    f"<parameter=append_rows>{rows_json}</parameter>"
                    "<parameter=sum_column>Amount</parameter>"
                    "</function></tool_call>"
                ),
                "Updated budget.csv with Chair and Total sum.",
            ]
        return [
            plan_json,
            f"<tool_call><function=read_spreadsheet><parameter=path>{csv_path}</parameter></function></tool_call>",
            "Read budget.csv.",
        ]

    def test_run_planned_records_recipe_when_verified_complete_and_clean(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        inf = _ScriptedInference(self._make_budget_plan_and_replies(csv_path, perform_update=True))
        fake_mem = _FakeEpisodicMemory()

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-ep-pass",
            verify_with_subagent=True,
        )

        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertIsNotNone(res["verification"])
        self.assertTrue(res["verification"]["passed"])
        self.assertEqual(res["final_audit"].get("integrity"), "clean")

        # SubAgentRunner retrieved from episodic_memory before Turn 1
        self.assertGreaterEqual(len(fake_mem.retrieve_calls), 1)
        # Turn-1 prompt of subagent (calls[1]; calls[0] is planner) has hint in user, not system
        subagent_p1 = inf.calls[1]
        self.assertNotIn("Verified Past Patterns", _extract_block(subagent_p1, "system"))
        self.assertIn("Verified Past Patterns", _extract_block(subagent_p1, "user", 0))

        # record_success called exactly once with clean goal, capability, and tool_history
        self.assertEqual(len(fake_mem.record_calls), 1)
        rec = fake_mem.record_calls[0]
        self.assertEqual(rec["objective"], objective)
        self.assertEqual(rec["capability"], "documents")
        self.assertTrue(len(rec["tool_history"]) >= 1)
        self.assertEqual(rec["tool_history"][0]["tool"], "update_spreadsheet")

    def test_run_planned_override_memory_arg_takes_precedence(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        inf = _ScriptedInference(self._make_budget_plan_and_replies(csv_path, perform_update=True))
        mem_default = _FakeEpisodicMemory()
        mem_override = _FakeEpisodicMemory()

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
            episodic_memory=mem_default,
        )
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-ep-override",
            verify_with_subagent=True,
            episodic_memory=mem_override,
        )
        self.assertTrue(res["success"], res)
        self.assertEqual(len(mem_default.record_calls), 0)
        self.assertEqual(len(mem_override.record_calls), 1)

    def test_run_planned_does_not_record_without_verifier(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        inf = _ScriptedInference(self._make_budget_plan_and_replies(csv_path, perform_update=True))
        fake_mem = _FakeEpisodicMemory()

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-ep-unverified",
            verify_with_subagent=False,
        )
        self.assertEqual(res["status"], "complete")
        self.assertIsNone(res["verification"])
        self.assertEqual(len(fake_mem.record_calls), 0)

    def test_run_planned_does_not_record_when_verification_fails(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        inf = _ScriptedInference(self._make_budget_plan_and_replies(csv_path, perform_update=False))
        fake_mem = _FakeEpisodicMemory()

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-ep-verif-fail",
            verify_with_subagent=True,
            max_verification_repairs=0,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "verification_failed")
        self.assertEqual(len(fake_mem.record_calls), 0)

    def test_run_planned_does_not_record_when_step_fails(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Update budget.csv",
                    "description": f"Update {csv_path} with Chair row",
                    "role": "documents",
                }
            ]
        })
        inf = _ScriptedInference([plan_json, "I cannot do that.", "Still no tool call."])
        fake_mem = _FakeEpisodicMemory()

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            workspace_root=self.root,
            llm_planning=True,
            allow_replan=False,
            task_id="task-ep-step-fail",
            verify_with_subagent=True,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "failed")
        self.assertEqual(len(fake_mem.record_calls), 0)

    def test_run_planned_does_not_record_when_integrity_is_not_clean(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        inf = _ScriptedInference(self._make_budget_plan_and_replies(csv_path, perform_update=True))
        fake_mem = _FakeEpisodicMemory()

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )

        orig_verify_final = self.auditor.verify_final_state

        def _dirty_final_state(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            rep = orig_verify_final(*args, **kwargs)
            rep["integrity"] = "suspect"
            return rep

        with patch.object(self.auditor, "verify_final_state", side_effect=_dirty_final_state):
            res = loop.run_planned(
                objective,
                inference_fn=inf,
                workspace_root=self.root,
                llm_planning=True,
                task_id="task-ep-dirty",
                verify_with_subagent=True,
            )

        self.assertEqual(res["status"], "complete")
        self.assertEqual(res["final_audit"].get("integrity"), "suspect")
        self.assertEqual(len(fake_mem.record_calls), 0)

    def test_run_planned_swallows_sqlite_error_on_record_success(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        inf = _ScriptedInference(self._make_budget_plan_and_replies(csv_path, perform_update=True))
        fake_mem = _FakeEpisodicMemory(raise_on_record=sqlite3.OperationalError("disk I/O error"))

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
            episodic_memory=fake_mem,
        )
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-ep-sqlite-err",
            verify_with_subagent=True,
        )
        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertEqual(len(fake_mem.record_calls), 1)

    def test_run_planned_episodic_memory_none_backward_compatible(self) -> None:
        csv_path = self._write_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"
        inf = _ScriptedInference(self._make_budget_plan_and_replies(csv_path, perform_update=True))

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        self.assertIsNone(loop.episodic_memory)
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-ep-none",
            verify_with_subagent=True,
        )
        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertNotIn("Verified Past Patterns", inf.calls[1])


if __name__ == "__main__":
    unittest.main()

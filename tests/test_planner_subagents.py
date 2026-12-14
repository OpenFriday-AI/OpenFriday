"""
Comprehensive unit & integration tests for Milestone 2:
- TaskPlanner (`friday_harness/planner.py`): LLM JSON planning, hybrid fallback,
  quote-safe compound cross-domain decomposition, and bounded recovery replanning.
- Specialist Subagent Engine (`friday_harness/subagents.py`): SharedBlackboard,
  SubAgentRegistry (all 11 roles), SubAgentRunner isolated prompting, runtime tool
  scope isolation, deterministic auditing, HITL approval/blocking, token streaming.
- FridayAgentLoop integration (`friday_harness/agent_loop.py`): `run_planned(...)`,
  `run(..., enable_subagents=True)`, `run(..., on_event=...)`, cancellation via
  `abort_event`, `RunLedger` output + crash safety, and `AgentEvent` sequence integrity.
"""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List

import friday_harness
from friday_harness import (
    ActionParser,
    AgentEvent,
    AgentEventType,
    AgentPhase,
    DeterministicAuditor,
    EnvironmentSnapshot,
    FridayAgentLoop,
    FridayComputer,
    HermesPromptBuilder,
    PlanStep,
    PlanStepStatus,
    SafetyPolicy,
    SharedBlackboard,
    SubAgentRegistry,
    SubAgentRunner,
    SubAgentStepResult,
    TaskPlanner,
    get_action_schema,
)


class _ScriptedInference:
    """Deterministic scripted inference engine supporting both `.generate()` and callable usage."""

    def __init__(self, responses: List[str], *, stream_chunks: bool = False):
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []
        self.stream_chunks = stream_chunks

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        on_token=None,
        **kwargs,
    ) -> Dict[str, Any]:
        self.calls.append({
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "kwargs": dict(kwargs),
        })
        text = self.responses.pop(0) if self.responses else "Done."
        if self.stream_chunks and on_token is not None:
            for tok in text.split(" "):
                on_token(tok + " ")
        return {"text": text}

    def __call__(self, prompt: str, **kwargs) -> Dict[str, Any]:
        return self.generate(prompt, **kwargs)


class TestExportsAndRegistry(unittest.TestCase):
    def test_exports_present(self):
        expected = (
            "PlanStepStatus",
            "PlanStep",
            "TaskPlan",
            "TaskPlanner",
            "SharedBlackboard",
            "SubAgentSpec",
            "SubAgentRegistry",
            "SubAgentStepResult",
            "SubAgentRunner",
        )
        for name in expected:
            self.assertIn(name, friday_harness.__all__)
            self.assertTrue(hasattr(friday_harness, name))

    def test_registry_has_11_specialists_with_canonical_tools(self):
        reg = SubAgentRegistry()
        specs = reg.list_specs()
        self.assertEqual(len(specs), 11)
        roles = {s.role for s in specs}
        self.assertEqual(
            roles,
            {
                "files",
                "code",
                "email",
                "calendar",
                "documents",
                "browser",
                "media",
                "communications",
                "daily_ops",
                "system",
                "gui",
            },
        )
        known_tools = set(HermesPromptBuilder._ALL_TOOL_SPECS.keys())
        for spec in specs:
            self.assertTrue(spec.allowed_tools)
            for tool in spec.allowed_tools:
                self.assertIn(tool, known_tools, f"Tool '{tool}' in role '{spec.role}' missing from _ALL_TOOL_SPECS")

        # Alias and text resolution
        self.assertEqual(reg.get("fileops").role, "files")
        self.assertEqual(reg.get("coder").role, "code")
        self.assertEqual(reg.resolve_role("mail").role, "email")
        self.assertEqual(reg.resolve_role("", text="draft a summary report").role, "documents")
        self.assertEqual(reg.resolve_role("", text="add a todo for Monday").role, "calendar")
        self.assertEqual(reg.resolve_role("", text="create folder /tmp/archive").role, "files")

        catalog = reg.format_catalog_for_planner()
        self.assertEqual(ActionParser.strip_emojis(catalog), catalog)
        self.assertLess(len(catalog), 2200)
        for role in roles:
            self.assertIn(f"- {role}:", catalog)

    def test_action_schema_covers_all_subagent_registry_tools(self):
        reg = SubAgentRegistry()
        schema = get_action_schema()
        names = [entry["name"] for entry in schema]
        self.assertEqual(len(names), len(set(names)), "Duplicate tool names found in get_action_schema()")
        schema_by_name = {entry["name"]: entry for entry in schema}

        registry_tools = set()
        for spec in reg.list_specs():
            for tool in spec.allowed_tools:
                registry_tools.add(tool)
                self.assertIn(
                    tool,
                    schema_by_name,
                    f"Tool '{tool}' from specialist '{spec.role}' is missing from get_action_schema()",
                )
                entry = schema_by_name[tool]
                self.assertIsInstance(entry.get("description"), str)
                self.assertTrue(entry["description"].strip())
                params = entry.get("parameters")
                self.assertIsInstance(params, dict)
                self.assertEqual(params.get("type"), "object")
                self.assertIsInstance(params.get("properties"), dict)
                # Ensure compact JSON serialization succeeds cleanly
                serialized = json.dumps(entry, ensure_ascii=False)
                self.assertNotIn("\n", serialized)
        self.assertGreaterEqual(len(schema_by_name), len(registry_tools))


class TestSharedBlackboard(unittest.TestCase):
    def test_handoff_redaction_and_bounds(self):
        bb = SharedBlackboard(objective="Process reports and send secret summary", workspace_root="/tmp/ws")
        # Before any prior steps/artifacts/facts exist, render_for_subagent must be empty and never echo objective
        self.assertEqual(bb.render_for_subagent(max_chars=900), "")

        bb.add_fact("api_key", "sk-secret1234567890abcdef")
        bb.add_fact("unread_count", 3)
        bb.add_artifact("/tmp/ws/report.md")
        bb.add_artifact("/tmp/ws/report.md")  # dedupe

        step_res = SubAgentStepResult(
            step_id="step_1",
            subagent_role="email",
            subagent_name="EmailAgent",
            status="done",
            summary="Checked inbox with Bearer secret_token_123456",
            verified_facts={"email_checked": True, "password": "topsecretpassword"},
            artifacts=["/tmp/ws/inbox.txt"],
            audit_passed=True,
        )
        bb.record_step(step_res)

        self.assertEqual(bb.artifacts, ["/tmp/ws/report.md", "/tmp/ws/inbox.txt"])
        rendered = bb.render_for_subagent(max_chars=900)
        self.assertNotIn("Process reports", rendered)
        self.assertNotIn("send secret summary", rendered)
        self.assertNotIn("sk-secret1234567890abcdef", rendered)
        self.assertNotIn("secret_token_123456", rendered)
        self.assertNotIn("topsecretpassword", rendered)
        self.assertIn("step_1 (EmailAgent)", rendered)
        self.assertIn("/tmp/ws/report.md", rendered)
        self.assertLessEqual(len(rendered), 900)

        short = bb.render_for_subagent(max_chars=80)
        self.assertLessEqual(len(short), 80)

        serialized = json.dumps(bb.to_dict())
        self.assertNotIn("sk-secret1234567890abcdef", serialized)
        self.assertNotIn("topsecretpassword", serialized)


class TestTaskPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = TaskPlanner(max_plan_steps=8)

    def test_llm_json_planning_strips_thought_and_maps_roles(self):
        llm_reply = (
            "<thought>Break into two clean steps.</thought>\n"
            "```json\n"
            '{"steps": ['
            '{"title": "Inspect Inbox", "description": "Check unread emails in Inbox", '
            '"role": "mail", "verification": "Unread count checked"},'
            '{"title": "Add follow-up todo", "description": "Add todo item Follow up on inbox", '
            '"role": "todo", "verification": "Todo added"}'
            "]}\n"
            "```"
        )
        plan = self.planner.create_plan(
            "Check unread emails and add a follow-up todo",
            task_id="task-llm-1",
            inference_fn=lambda prompt: llm_reply,
            use_llm=True,
        )
        self.assertEqual(plan.planning_source, "llm")
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual(plan.steps[0].id, "step_1")
        self.assertEqual(plan.steps[0].subagent_role, "email")
        self.assertEqual(plan.steps[0].subagent_name, "EmailAgent")
        self.assertEqual(plan.steps[1].id, "step_2")
        self.assertEqual(plan.steps[1].subagent_role, "calendar")
        self.assertEqual(plan.steps[1].depends_on, ["step_1"])
        self.assertEqual(plan.progress_pct(), 0)
        ui_payload = plan.to_ui_payload()
        self.assertEqual(ui_payload["task_id"], "task-llm-1")
        self.assertEqual(ui_payload["plan_version"], 1)
        self.assertEqual(len(ui_payload["subtasks"]), 2)
        self.assertIn("subagent_role", ui_payload["subtasks"][0])
        self.assertIn("subagent_name", ui_payload["subtasks"][0])

    def test_compound_cross_domain_deterministic_and_hybrid_planning(self):
        goal = "Check unread emails, draft a summary report, and add a todo"
        det_plan = self.planner.create_plan(goal, task_id="task-det", use_llm=False)
        self.assertEqual(det_plan.planning_source, "deterministic")
        self.assertEqual([s.subagent_role for s in det_plan.steps], ["email", "documents", "calendar"])
        self.assertEqual(det_plan.steps[2].depends_on, ["step_2"])

        # Hybrid fallback when LLM collapses multi-clause goal into 1 step
        collapsed_llm = '{"steps": [{"title": "Do everything", "description": "Handle full task", "role": "email"}]}'
        hyb_plan = self.planner.create_plan(
            goal,
            task_id="task-hyb",
            inference_fn=lambda prompt: collapsed_llm,
            use_llm=True,
        )
        self.assertEqual(hyb_plan.planning_source, "hybrid")
        self.assertEqual([s.subagent_role for s in hyb_plan.steps], ["email", "documents", "calendar"])

    def test_quote_safe_splitting_and_file_workflow(self):
        quoted_goal = "Take a note titled 'Groceries' saying 'milk, eggs, and bread'"
        q_plan = self.planner.create_plan(quoted_goal, task_id="task-q", use_llm=False)
        self.assertEqual(len(q_plan.steps), 1)
        self.assertEqual(q_plan.steps[0].subagent_role, "documents")

        files_goal = "Create folder /tmp/box, rename /tmp/a.txt to b.txt, and move /tmp/b.txt to /tmp/box"
        f_plan = self.planner.create_plan(files_goal, task_id="task-f", use_llm=False)
        self.assertEqual(len(f_plan.steps), 3)
        self.assertTrue(all(s.subagent_role == "files" for s in f_plan.steps))

    def test_invalid_llm_output_falls_back_cleanly(self):
        plan = self.planner.create_plan(
            "Check unread emails and add a todo 'Reply'",
            task_id="task-bad-json",
            inference_fn=lambda prompt: "Sorry I forgot the JSON format!",
            use_llm=True,
        )
        self.assertEqual(plan.planning_source, "deterministic")
        self.assertEqual(len(plan.steps), 2)

    def test_bounded_replan_on_missing_file_and_once_per_step_guard(self):
        plan = self.planner.create_plan(
            "Read /tmp/missing.txt and add a todo 'Reviewed'",
            task_id="task-replan",
            use_llm=False,
        )
        self.assertEqual(len(plan.steps), 2)
        first = plan.steps[0]
        first.status = PlanStepStatus.FAILED
        first.error = "File not found: /tmp/missing.txt"
        bb = SharedBlackboard(objective=plan.objective)

        replanned = self.planner.replan_on_failure(
            plan,
            first,
            "No such file or directory: /tmp/missing.txt",
            bb,
            use_llm=False,
        )
        self.assertIsNotNone(replanned)
        self.assertEqual(replanned.version, 2)
        self.assertEqual(first.status, PlanStepStatus.SKIPPED)
        self.assertEqual([s.id for s in replanned.steps], ["step_1", "step_1_r1", "step_1_r2", "step_2"])
        self.assertEqual(replanned.steps[1].subagent_role, "files")
        self.assertEqual(replanned.steps[3].depends_on, ["step_1_r2"])
        self.assertEqual(replanned.next_pending_step().id, "step_1_r1")

        # Second replan on same root step or on a recovery step is refused (bounded)
        self.assertIsNone(self.planner.replan_on_failure(replanned, first, "No such file", bb, use_llm=False))
        rec_step = replanned.get_step("step_1_r2")
        self.assertIsNone(self.planner.replan_on_failure(replanned, rec_step, "No such file", bb, use_llm=False))

        # Non-recoverable error returns None
        plan2 = self.planner.create_plan("Check weather in Austin", task_id="task-norec", use_llm=False)
        self.assertIsNone(self.planner.replan_on_failure(plan2, plan2.steps[0], "Network timeout", bb, use_llm=False))

    def test_llm_replan_and_plan_lifecycle_helpers(self):
        plan = self.planner.create_plan("Run pytest -q", task_id="task-llm-rec", use_llm=False)
        step = plan.get_step("step_1")
        self.assertIsNotNone(step)
        step.status = PlanStepStatus.ACTIVE
        self.assertEqual(plan.progress_pct(), 45)
        step.status = PlanStepStatus.FAILED
        self.assertTrue(plan.has_failed())
        self.assertFalse(plan.has_blocked())
        self.assertFalse(plan.is_complete())

        bb = SharedBlackboard(objective=plan.objective)
        llm_recovery = (
            '{"steps": [{"title": "Inspect failing test", "description": "Read test_app.py", "role": "code"}]}'
        )
        replanned = self.planner.replan_on_failure(
            plan,
            step,
            "AssertionError in test_app.py",
            bb,
            inference_fn=lambda p: llm_recovery,
            use_llm=True,
        )
        self.assertIsNotNone(replanned)
        self.assertEqual(replanned.version, 2)
        self.assertFalse(replanned.has_failed())
        rec = replanned.get_step("step_1_r1")
        self.assertIsNotNone(rec)
        rec.status = PlanStepStatus.DONE
        self.assertTrue(replanned.is_complete())
        self.assertEqual(replanned.progress_pct(), 100)

        # Title sanitization: emojis stripped & capped <= 96 chars
        noisy = PlanStep(
            id="step_x",
            index=0,
            title="🚀 " + ("A" * 120),
            description="Check status ✅",
            subagent_role="files",
            subagent_name="FileOps",
            domain="files",
            allowed_tools=["list_files"],
        )
        self.assertLessEqual(len(noisy.title), 96)
        self.assertEqual(ActionParser.strip_emojis(noisy.title), noisy.title)
        self.assertEqual(ActionParser.strip_emojis(noisy.description), noisy.description)

    def test_planner_native_think_prefill_and_replan_deduplication(self):
        # 1. LLM planner and replan prompts open generation with native <think></think>
        planner_prompt = self.planner._build_llm_planner_prompt(
            "Create folder /tmp/notes and write /tmp/notes/todo.txt with 'Buy milk'"
        )
        self.assertTrue(planner_prompt.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("VERBATIM", planner_prompt)
        self.assertIn('{"steps":[', planner_prompt)

        plan = self.planner.create_plan(
            "Create folder /tmp/notes, rename /tmp/notes/a.txt to b.txt, and move /tmp/notes/b.txt to /tmp/archive",
            task_id="task-dedupe",
            use_llm=False,
        )
        self.assertEqual(len(plan.steps), 3)
        self.assertEqual([s.subagent_role for s in plan.steps], ["files", "files", "files"])
        first = plan.steps[0]
        first.status = PlanStepStatus.FAILED
        bb = SharedBlackboard(objective=plan.objective)

        replan_prompt = self.planner._build_replan_prompt(plan, first, "Permission denied", bb)
        self.assertTrue(replan_prompt.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("do NOT duplicate", replan_prompt)

        # 2. LLM replan emits one genuine recovery step + one duplicate of pending step_2 -> duplicate dropped
        llm_with_dup = json.dumps({
            "steps": [
                {
                    "title": "Create /tmp/notes directory safely",
                    "description": "Create directory /tmp/notes using create_folder",
                    "role": "files",
                    "verification": "Folder exists",
                },
                {
                    "title": "Rename /tmp/notes/a.txt to b.txt",
                    "description": "rename /tmp/notes/a.txt to b.txt",
                    "role": "files",
                    "verification": "File renamed",
                },
            ]
        })
        replanned = self.planner.replan_on_failure(
            plan,
            first,
            "Folder creation failed",
            bb,
            inference_fn=lambda p: llm_with_dup,
            use_llm=True,
        )
        self.assertIsNotNone(replanned)
        self.assertEqual(replanned.version, 2)
        self.assertEqual([s.id for s in replanned.steps], ["step_1", "step_1_r1", "step_2", "step_3"])
        self.assertEqual(replanned.steps[2].depends_on, ["step_1_r1"])

        # 3. If ALL LLM recovery candidates duplicate existing pending steps, replan returns None cleanly
        plan_all_dup = self.planner.create_plan(
            "Create folder /tmp/box and rename /tmp/a.txt to b.txt",
            task_id="task-all-dup",
            use_llm=False,
        )
        step1 = plan_all_dup.steps[0]
        step1.status = PlanStepStatus.FAILED
        only_dup_reply = json.dumps({
            "steps": [
                {
                    "title": "Rename /tmp/a.txt to b.txt",
                    "description": "rename /tmp/a.txt to b.txt",
                    "role": "files",
                }
            ]
        })
        res_none = self.planner.replan_on_failure(
            plan_all_dup,
            step1,
            "Unexpected error",
            SharedBlackboard(objective=plan_all_dup.objective),
            inference_fn=lambda p: only_dup_reply,
            use_llm=True,
        )
        self.assertIsNone(res_none)
        self.assertEqual(plan_all_dup.version, 1)
        self.assertEqual(step1.status, PlanStepStatus.FAILED)
        self.assertEqual([s.id for s in plan_all_dup.steps], ["step_1", "step_2"])


class TestPlannedSubAgentExecution(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.policy = SafetyPolicy()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_cross_domain_1by1_blackboard_handoff_and_event_sequence(self):
        report_path = self.root / "inbox_summary.md"
        scripted = _ScriptedInference(
            [
                # Step 1 (email): check_email -> summary
                "<thought>Check unread emails.</thought>\n"
                "<tool_call><function=check_email><parameter=folder>Inbox</parameter>"
                "<parameter=unread_only>true</parameter></function></tool_call>",
                "Found unread messages in Inbox.",
                # Step 2 (documents): draft_report -> summary
                "<thought>Draft summary report based on inbox.</thought>\n"
                f"<tool_call><function=draft_report><parameter=title>Inbox Summary</parameter>"
                f"<parameter=content>Reviewed unread emails from Inbox.</parameter>"
                f"<parameter=output_path>{report_path}</parameter></function></tool_call>",
                "Saved inbox summary report.",
                # Step 3 (calendar): add_todo -> summary
                "<thought>Add follow-up todo.</thought>\n"
                "<tool_call><function=add_todo><parameter=task>Follow up on inbox summary</parameter></function></tool_call>",
                "Added todo item.",
            ],
            stream_chunks=True,
        )
        events: List[AgentEvent] = []
        tokens: List[str] = []
        plan_callbacks = []
        progress_callbacks = []
        run_dir = self.root / "ledger_cross_domain"

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            "Check unread emails, draft a summary report, and add a todo 'Follow up on inbox summary'",
            inference_fn=scripted,
            on_token=tokens.append,
            on_plan=plan_callbacks.append,
            on_progress=progress_callbacks.append,
            on_event=events.append,
            run_dir=run_dir,
            workspace_root=self.root,
            llm_planning=False,
            task_id="task-cross-1",
        )

        self.assertEqual(res["status"], "complete")
        self.assertTrue(res["success"])
        self.assertTrue(report_path.is_file())
        self.assertEqual(len(res["subagent_results"]), 3)
        self.assertEqual([r["subagent_role"] for r in res["subagent_results"]], ["email", "documents", "calendar"])
        self.assertEqual(len(plan_callbacks), 1)
        self.assertEqual(len(progress_callbacks), 3)
        self.assertTrue(len(tokens) > 0)

        # Verify SharedBlackboard handoff appeared in Step 2 & Step 3 prompts
        # Calls: 0,1 = step_1; 2,3 = step_2; 4,5 = step_3
        step2_prompt = scripted.calls[2]["prompt"]
        step3_prompt = scripted.calls[4]["prompt"]
        self.assertIn("step_1 (EmailAgent)", step2_prompt)
        self.assertIn("email_checked=True", step2_prompt)
        self.assertIn(str(report_path), step3_prompt)
        self.assertIn("step_2 (DocWriter)", step3_prompt)

        # Verify zero-emoji summary
        self.assertEqual(ActionParser.strip_emojis(res["final_text"]), res["final_text"])

        # Verify RunLedger outputs
        self.assertTrue((run_dir / "events.jsonl").is_file())
        self.assertTrue((run_dir / "rounds.jsonl").is_file())
        self.assertTrue((run_dir / "report.json").is_file())
        self.assertEqual(Path(res["ledger_path"]).resolve(), (run_dir / "report.json").resolve())
        report_data = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report_data["status"], "complete")

        # Verify AgentEvent sequence integrity
        ev_types = [e.event_type for e in events]
        self.assertEqual(ev_types[0], AgentEventType.TASK_STARTED)
        self.assertEqual(ev_types[-1], AgentEventType.TASK_FINISHED)
        self.assertIn(AgentEventType.PLAN_CREATED, ev_types)
        self.assertIn(AgentEventType.PLAN_UPDATED, ev_types)
        self.assertIn(AgentEventType.TOKEN_DELTA, ev_types)
        self.assertEqual(ev_types.count(AgentEventType.SUBAGENT_STARTED), 3)
        self.assertEqual(ev_types.count(AgentEventType.SUBAGENT_FINISHED), 3)

        started_traces = [e.trace_id for e in events if e.event_type == AgentEventType.TOOL_STARTED]
        finished_traces = [e.trace_id for e in events if e.event_type == AgentEventType.TOOL_FINISHED]
        audit_traces = [e.trace_id for e in events if e.event_type == AgentEventType.AUDIT_RESULT]
        self.assertEqual(started_traces, finished_traces)
        self.assertEqual(started_traces, audit_traces)
        self.assertEqual(len(started_traces), 3)

    def test_scoped_tool_isolation_blocks_out_of_scope_call_and_recovers(self):
        target_dir = self.root / "scoped_folder"
        scripted = _ScriptedInference([
            # Turn 1: FileOps tries to run bash (disallowed for FileOps!)
            "<thought>Try bash mkdir.</thought>\n"
            f"<tool_call><function=bash><parameter=command>mkdir -p {target_dir}</parameter></function></tool_call>",
            # Turn 2: FileOps recovers using allowed create_folder tool
            "<thought>Use create_folder instead.</thought>\n"
            f"<tool_call><function=create_folder><parameter=path>{target_dir}</parameter></function></tool_call>",
            "Created the folder.",
        ])
        events: List[AgentEvent] = []
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            f"Create folder {target_dir}",
            inference_fn=scripted,
            on_event=events.append,
            llm_planning=False,
            workspace_root=self.root,
        )

        # Prompt for FileOps must expose create_folder in native <tools> and NOT expose bash or draft_email
        first_prompt = scripted.calls[0]["prompt"]
        self.assertIn("<tools>\n", first_prompt)
        self.assertIn('"name": "create_folder"', first_prompt)
        self.assertNotIn('"name": "bash"', first_prompt)
        self.assertNotIn('"name": "draft_email"', first_prompt)
        self.assertNotIn("<thought>", first_prompt)
        self.assertTrue(first_prompt.endswith("<|im_start|>assistant\n<think></think>"))

        # Turn 1 was rejected by scope isolation, Turn 2 succeeded via create_folder
        self.assertEqual(res["status"], "complete")
        self.assertTrue(target_dir.is_dir())
        audit_events = [e for e in events if e.event_type == AgentEventType.AUDIT_RESULT]
        self.assertEqual(len(audit_events), 2)
        self.assertFalse(audit_events[0].payload["passed"])
        self.assertIn("outside allowed scope", audit_events[0].payload["reason"])
        self.assertTrue(audit_events[1].payload["passed"])

    def test_step_failure_replanning_and_recovery_end_to_end(self):
        actual_file = self.root / "project_notes.txt"
        actual_file.write_text("Quarterly metrics: revenue up 18 percent.", encoding="utf-8")
        wrong_path = self.root / "missing_notes.txt"

        scripted = _ScriptedInference([
            # Step 1 (files): tries missing_notes.txt -> fails audit 3 times -> step_1 fails -> replan triggers!
            f"<tool_call><function=read_file><parameter=path>{wrong_path}</parameter></function></tool_call>",
            f"<tool_call><function=read_file><parameter=path>{wrong_path}</parameter></function></tool_call>",
            f"<tool_call><function=read_file><parameter=path>{wrong_path}</parameter></function></tool_call>",
            # Recovery step_1_r1 (files): find_files locates project_notes.txt
            "<tool_call><function=find_files><parameter=pattern>*notes.txt</parameter>"
            f"<parameter=base_dir>{self.root}</parameter></function></tool_call>",
            f"Located {actual_file}.",
            # Recovery step_1_r2 (files): reads discovered file
            f"<tool_call><function=read_file><parameter=path>{actual_file}</parameter></function></tool_call>",
            "Read quarterly metrics.",
        ])
        events: List[AgentEvent] = []
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            f"Read file {wrong_path}",
            inference_fn=scripted,
            on_event=events.append,
            llm_planning=False,
            allow_replan=True,
            workspace_root=self.root,
        )

        self.assertEqual(res["status"], "complete")
        self.assertTrue(res["success"])
        self.assertEqual(res["plan"]["version"], 2)
        step_ids = [s["id"] for s in res["plan"]["steps"]]
        self.assertEqual(step_ids, ["step_1", "step_1_r1", "step_1_r2"])
        self.assertEqual(res["plan"]["steps"][0]["status"], "skipped")
        self.assertEqual(res["plan"]["steps"][1]["status"], "done")
        self.assertEqual(res["plan"]["steps"][2]["status"], "done")
        # Discovered file artifact was handed off on SharedBlackboard to step_1_r2
        self.assertIn(str(actual_file), res["blackboard"]["artifacts"])

    @unittest.skipIf(sys.platform == "win32", "POSIX rm -f shell command")
    def test_hitl_blocking_and_approval_events(self):
        target_file = self.root / "deleteme.txt"
        target_file.write_text("temp", encoding="utf-8")

        # 1. Fail-closed block when human_hook=None
        scripted_block = _ScriptedInference([
            f"<tool_call><function=bash><parameter=command>rm -f {target_file}</parameter></function></tool_call>"
        ])
        events_block: List[AgentEvent] = []
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted_block,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res_block = loop.run_planned(
            f"Run bash command rm -f {target_file}",
            inference_fn=scripted_block,
            on_event=events_block.append,
            human_hook=None,
            llm_planning=False,
        )
        self.assertEqual(res_block["status"], "blocked")
        self.assertFalse(res_block["success"])
        self.assertTrue(res_block["needs_human_confirmation"])
        self.assertIsNotNone(res_block["pending_action"])
        self.assertTrue(target_file.exists())
        ev_types_block = [e.event_type for e in events_block]
        self.assertIn(AgentEventType.APPROVAL_REQUESTED, ev_types_block)
        self.assertEqual(ev_types_block[-1], AgentEventType.TASK_FINISHED)

        # 2. Denied by human_hook -> APPROVAL_REQUESTED + APPROVAL_RESOLVED(approved=False)
        scripted_deny = _ScriptedInference([
            f"<tool_call><function=bash><parameter=command>rm -f {target_file}</parameter></function></tool_call>"
        ])
        events_deny: List[AgentEvent] = []
        res_deny = loop.run_planned(
            f"Run bash command rm -f {target_file}",
            inference_fn=scripted_deny,
            on_event=events_deny.append,
            human_hook=lambda *a: False,
            llm_planning=False,
        )
        self.assertEqual(res_deny["status"], "blocked")
        self.assertTrue(target_file.exists())
        resolved_deny = [e for e in events_deny if e.event_type == AgentEventType.APPROVAL_RESOLVED]
        self.assertEqual(len(resolved_deny), 1)
        self.assertFalse(resolved_deny[0].payload["approved"])

        # 3. Approved by human_hook -> executes and completes
        scripted_ok = _ScriptedInference([
            f"<tool_call><function=bash><parameter=command>rm -f {target_file}</parameter></function></tool_call>",
            "File removed.",
        ])
        events_ok: List[AgentEvent] = []
        res_ok = loop.run_planned(
            f"Run bash command rm -f {target_file}",
            inference_fn=scripted_ok,
            on_event=events_ok.append,
            human_hook=lambda *a: True,
            llm_planning=False,
        )
        self.assertEqual(res_ok["status"], "complete")
        self.assertTrue(res_ok["success"])
        self.assertFalse(target_file.exists())
        ev_types_ok = [e.event_type for e in events_ok]
        self.assertIn(AgentEventType.APPROVAL_REQUESTED, ev_types_ok)
        resolved_ok = [e for e in events_ok if e.event_type == AgentEventType.APPROVAL_RESOLVED]
        self.assertEqual(len(resolved_ok), 1)
        self.assertTrue(resolved_ok[0].payload["approved"])

    def test_cancellation_via_abort_event(self):
        abort_ev = threading.Event()
        events: List[AgentEvent] = []
        scripted = _ScriptedInference([
            "<tool_call><function=check_email><parameter=folder>Inbox</parameter></function></tool_call>",
            "Inbox checked.",
            "<tool_call><function=add_todo><parameter=task>Should not run</parameter></function></tool_call>",
            "Done.",
        ])

        def _on_event(ev: AgentEvent) -> None:
            events.append(ev)
            if ev.event_type == AgentEventType.SUBAGENT_FINISHED and ev.step_id == "step_1":
                abort_ev.set()

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
        )
        res = loop.run_planned(
            "Check unread emails and add a todo 'Should not run'",
            inference_fn=scripted,
            on_event=_on_event,
            abort_event=abort_ev,
            llm_planning=False,
        )
        self.assertEqual(res["status"], "cancelled")
        self.assertFalse(res["success"])
        self.assertEqual(len(res["subagent_results"]), 1)
        self.assertEqual(res["plan"]["steps"][0]["status"], "done")
        self.assertEqual(res["plan"]["steps"][1]["status"], "pending")
        self.assertEqual(events[-1].event_type, AgentEventType.TASK_FINISHED)
        self.assertEqual(events[-1].phase, AgentPhase.CANCELLED)

    def test_no_action_retry_nudge_and_crash_safe_ledger(self):
        # No-action retry on Turn 1 recovers on Turn 2
        folder = self.root / "nudged_dir"
        scripted = _ScriptedInference([
            "I will create the folder for you now.",
            f"<tool_call><function=create_folder><parameter=path>{folder}</parameter></function></tool_call>",
            "Created the folder.",
        ])
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
        )
        res = loop.run_planned(f"Create folder {folder}", inference_fn=scripted, llm_planning=False)
        self.assertEqual(res["status"], "complete")
        self.assertTrue(folder.is_dir())

        # Crash-safe RunLedger writes fallback report.json even on unexpected error
        crash_dir = self.root / "crash_ledger"

        def _boom(prompt: str, **kwargs):
            raise RuntimeError("Simulated inference crash")

        with self.assertRaises(RuntimeError):
            loop.run_planned(
                "Check unread emails",
                inference_fn=_boom,
                run_dir=crash_dir,
                llm_planning=False,
            )
        self.assertTrue((crash_dir / "report.json").is_file())
        fallback_rep = json.loads((crash_dir / "report.json").read_text(encoding="utf-8"))
        self.assertFalse(fallback_rep["success"])
        self.assertIn("Simulated inference crash", fallback_rep["error"])

    def test_agent_loop_run_delegation_and_legacy_on_event(self):
        # 1. enable_subagents=True delegates cleanly to run_planned
        folder = self.root / "delegated_dir"
        scripted = _ScriptedInference([
            f"<tool_call><function=create_folder><parameter=path>{folder}</parameter></function></tool_call>",
            "Folder ready.",
        ])
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
        )
        res = loop.run(
            f"Create folder {folder}",
            enable_subagents=True,
            llm_planning=False,
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "complete")
        self.assertIn("plan", res)
        self.assertIn("subagent_results", res)
        self.assertTrue(folder.is_dir())

        # 2. Standard run() with on_event emits structured events while keeping legacy shape
        folder2 = self.root / "legacy_ev_dir"
        scripted2 = _ScriptedInference([
            f"<tool_call><function=create_folder><parameter=path>{folder2}</parameter></function></tool_call>",
            "Done.",
        ])
        legacy_events: List[AgentEvent] = []
        loop2 = FridayAgentLoop(
            computer=self.computer,
            inference=scripted2,
            auditor=self.auditor,
            safety_policy=self.policy,
        )
        res2 = loop2.run(
            f"Create folder {folder2}",
            on_event=legacy_events.append,
            enable_subagents=False,
        )
        self.assertTrue(res2["success"])
        self.assertTrue(folder2.is_dir())
        legacy_types = [e.event_type for e in legacy_events]
        self.assertEqual(legacy_types[0], AgentEventType.TASK_STARTED)
        self.assertIn(AgentEventType.PLAN_CREATED, legacy_types)
        self.assertIn(AgentEventType.TOOL_STARTED, legacy_types)
        self.assertIn(AgentEventType.AUDIT_RESULT, legacy_types)
        self.assertIn(AgentEventType.TOOL_FINISHED, legacy_types)
        self.assertEqual(legacy_types[-1], AgentEventType.TASK_FINISHED)

    def test_fileops_3_step_workflow_and_email_send_hard_block(self):
        box_dir = self.root / "box"
        src_file = self.root / "orig.txt"
        src_file.write_text("hello world", encoding="utf-8")
        renamed_file = self.root / "renamed.txt"

        scripted = _ScriptedInference([
            f"<tool_call><function=create_folder><parameter=path>{box_dir}</parameter></function></tool_call>",
            "Folder created.",
            f"<tool_call><function=rename_file><parameter=path>{src_file}</parameter>"
            "<parameter=new_name>renamed.txt</parameter></function></tool_call>",
            "File renamed.",
            f"<tool_call><function=move_file><parameter=src_path>{renamed_file}</parameter>"
            f"<parameter=dest_dir>{box_dir}</parameter></function></tool_call>",
            "File moved.",
        ])
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            f"Create folder {box_dir}, rename {src_file} to renamed.txt, and move {renamed_file} to {box_dir}",
            inference_fn=scripted,
            llm_planning=False,
            workspace_root=self.root,
        )
        self.assertEqual(res["status"], "complete")
        self.assertTrue((box_dir / "renamed.txt").is_file())
        self.assertEqual(len(res["subagent_results"]), 3)

        # send_email is hard-blocked by default even inside EmailAgent
        scripted_send = _ScriptedInference([
            "<tool_call><function=send_email><parameter=to>bob@example.com</parameter>"
            "<parameter=subject>Hi</parameter><parameter=body>Test</parameter></function></tool_call>"
        ])
        res_send = loop.run_planned(
            "Send an email to bob@example.com about Hi",
            inference_fn=scripted_send,
            llm_planning=False,
        )
        self.assertEqual(res_send["status"], "blocked")
        self.assertFalse(res_send["success"])
        self.assertTrue(res_send["verified_facts"].get("policy_blocked"))

    def test_native_lfm3_chatml_prompt_and_multiline_turn2_completion(self):
        reg = SubAgentRegistry()
        spec = reg.get("files")
        parser = ActionParser(self.computer, safety_policy=self.policy, workspace_root=self.root)
        runner = SubAgentRunner(
            computer=self.computer,
            parser=parser,
            auditor=self.auditor,
            prompt_builder=HermesPromptBuilder(),
            policy=self.policy,
            registry=reg,
            workspace_root=self.root,
        )
        target_file = self.root / "notes" / "todo.txt"
        step = PlanStep(
            id="step_1",
            index=0,
            title="Write todo note",
            description=f"Create file {target_file} with two lines of content",
            subagent_role="files",
            subagent_name="FileOps",
            domain="files",
            allowed_tools=["create_file", "read_file"],
            verification_hint=f"Verify {target_file} exists on disk.",
        )
        bb = SharedBlackboard(objective=f"Create {target_file}", workspace_root=str(self.root))
        env = EnvironmentSnapshot(work_dir=str(self.root))

        # 1. Verify Turn 1 native LFM3 ChatML format
        prompt_t1 = runner._build_step_prompt(
            step=step,
            spec=spec,
            blackboard=bb,
            env=env,
            step_dialogue=[],
            observation=None,
            prefill_thought=False,
        )
        self.assertIn("<|im_start|>system\n", prompt_t1)
        self.assertIn("<tools>\n", prompt_t1)
        self.assertIn("\n</tools><|im_end|>\n", prompt_t1)
        self.assertNotIn("<thought>", prompt_t1)
        self.assertNotIn("Overall Objective:", prompt_t1)
        self.assertNotIn("Prior Step Context:", prompt_t1)
        self.assertIn("Current Step (step_1):", prompt_t1)
        self.assertIn("Step Instruction:", prompt_t1)
        self.assertTrue(prompt_t1.endswith("<|im_start|>assistant\n<think></think>"))

        # Verify <tools> block has ONLY valid compact JSON schemas for step.allowed_tools
        tools_body = prompt_t1.split("<tools>\n", 1)[1].split("\n</tools>", 1)[0]
        tool_objs = [json.loads(line) for line in tools_body.splitlines() if line.strip()]
        self.assertEqual([t["name"] for t in tool_objs], ["create_file", "read_file"])

        # Verify prefill_thought=True preserves <thought>\n opener
        prompt_prefill = runner._build_step_prompt(
            step=step,
            spec=spec,
            blackboard=bb,
            env=env,
            step_dialogue=[],
            observation=None,
            prefill_thought=True,
        )
        self.assertTrue(prompt_prefill.endswith("<|im_start|>assistant\n<think>\n"))

        # 2. Verify Turn 1 native multiline <tool_call> -> Turn 2 <tool_response> -> DONE + SharedBlackboard
        native_multiline_call = (
            "<tool_call>\n"
            "<function=create_file>\n"
            "<parameter=path>\n"
            f"{target_file}\n"
            "</parameter>\n"
            "<parameter=content>\n"
            "Buy milk\n"
            "Call Alice\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        scripted = _ScriptedInference([
            native_multiline_call,
            f"Created {target_file} with the requested notes.",
        ])
        res = runner.execute_step(
            step,
            task_id="task-native-1",
            blackboard=bb,
            inference_fn=scripted,
            env_snapshot=env,
            prefill_thought=False,
        )
        self.assertEqual(res.status, "done")
        self.assertTrue(res.audit_passed)
        self.assertTrue(target_file.is_file())
        self.assertEqual(target_file.read_text(encoding="utf-8"), "Buy milk\nCall Alice")
        self.assertEqual(len(scripted.calls), 2)

        # Turn 2 prompt must contain native assistant <think></think> + <|im_start|>tool\n<tool_response>
        prompt_t2 = scripted.calls[1]["prompt"]
        self.assertIn("<|im_start|>assistant\n<think></think><tool_call>", prompt_t2)
        self.assertIn("<|im_start|>tool\n<tool_response>\n", prompt_t2)
        self.assertIn("<audit_status>VERIFIED:", prompt_t2)
        self.assertIn(
            "Status: VERIFIED. If the Step Instruction is now satisfied, "
            "respond with a concise 1-sentence summary and NO tool call.",
            prompt_t2,
        )
        self.assertIn("\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think></think>", prompt_t2)

        # Summary + tool output + artifact recorded on SharedBlackboard
        self.assertEqual(len(bb.step_summaries), 1)
        self.assertIn("Created", bb.step_summaries[0]["summary"])
        self.assertIn("step_1_output", bb.facts)
        self.assertIn(str(target_file), bb.artifacts)

    def test_strict_step_context_isolation_and_prior_output_handoff(self):
        report_path = self.root / "email_digest.md"
        objective = (
            "Check unread emails in Inbox, "
            f"draft a summary report to {report_path}, "
            "and add a todo 'Follow up on weekend hiking plan'"
        )
        scripted = _ScriptedInference([
            # Step 1 (EmailAgent): check unread emails
            "<tool_call><function=check_email><parameter=folder>Inbox</parameter>"
            "<parameter=unread_only>true</parameter></function></tool_call>",
            "Checked Inbox unread messages.",
            # Step 2 (DocWriter): draft report using unread email list handed off via Prior Step Context
            f"<tool_call><function=draft_report><parameter=title>Email Digest</parameter>"
            f"<parameter=content>Alex Rivera sent Weekend Coffee & Hiking Plan.</parameter>"
            f"<parameter=output_path>{report_path}</parameter></function></tool_call>",
            f"Saved email digest to {report_path}.",
            # Step 3 (CalendarOps): add follow-up todo
            "<tool_call><function=add_todo>"
            "<parameter=task>Follow up on weekend hiking plan</parameter></function></tool_call>",
            "Added follow-up todo.",
        ])
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=scripted,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            objective,
            inference_fn=scripted,
            workspace_root=self.root,
            llm_planning=False,
            task_id="task-isolation-1",
        )
        self.assertEqual(res["status"], "complete")
        self.assertEqual(len(scripted.calls), 6)

        # Calls 0,1 = step_1 (EmailAgent); 2,3 = step_2 (DocWriter); 4,5 = step_3 (CalendarOps)
        step1_t1 = scripted.calls[0]["prompt"]
        step1_t2 = scripted.calls[1]["prompt"]
        step2_t1 = scripted.calls[2]["prompt"]
        step3_t1 = scripted.calls[4]["prompt"]

        # 1. step_1 must NOT see Overall Objective or ANY future-step text
        self.assertNotIn("Overall Objective:", step1_t1)
        self.assertNotIn("Prior Step Context:", step1_t1)
        self.assertNotIn("draft a summary report", step1_t1.lower())
        self.assertNotIn(str(report_path), step1_t1)
        self.assertNotIn("add a todo", step1_t1.lower())
        self.assertNotIn("Follow up on weekend hiking plan", step1_t1)
        self.assertIn("Current Step (step_1):", step1_t1)
        self.assertIn("Step Instruction:", step1_t1)

        # 2. step_1 Turn 2 <tool_response> includes exact 1-line completion cue after VERIFIED audit
        self.assertIn(
            "Status: VERIFIED. If the Step Instruction is now satisfied, "
            "respond with a concise 1-sentence summary and NO tool call.",
            step1_t2,
        )

        # 3. step_2 receives Prior Step Context with exact unread email output from step_1,
        #    and STILL does NOT see Overall Objective or future step_3 text
        self.assertNotIn("Overall Objective:", step2_t1)
        self.assertNotIn("Follow up on weekend hiking plan", step2_t1)
        self.assertIn("Prior Step Context:", step2_t1)
        self.assertIn("step_1 (EmailAgent)", step2_t1)
        self.assertIn("step_1_output:", step2_t1)
        self.assertIn("Alex Rivera", step2_t1)
        self.assertIn("Weekend Coffee & Hiking Plan", step2_t1)

        # 4. step_3 receives Prior Step Context with step_1, step_2, and report artifact,
        #    without Overall Objective
        self.assertNotIn("Overall Objective:", step3_t1)
        self.assertIn("Prior Step Context:", step3_t1)
        self.assertIn("step_1 (EmailAgent)", step3_t1)
        self.assertIn("step_2 (DocWriter)", step3_t1)
        self.assertIn(str(report_path), step3_t1)

    def test_planner_overrides_files_role_to_system_for_backup_and_system_update(self):
        planner = TaskPlanner()
        backup_goal = "Backup /tmp/x/important to /tmp/x/backup.tar.gz"

        # 1. Single-step LLM plan misrouted to role='files' -> overridden to role='system' (SystemOps)
        llm_single_files = json.dumps({
            "steps": [{
                "title": "Create backup archive",
                "description": backup_goal,
                "role": "files",
                "verification": "Archive exists",
            }]
        })
        plan_single = planner.create_plan(
            backup_goal,
            task_id="task-bk-single",
            inference_fn=lambda _p: llm_single_files,
            use_llm=True,
        )
        self.assertEqual(len(plan_single.steps), 1)
        self.assertEqual(plan_single.steps[0].subagent_role, "system")
        self.assertEqual(plan_single.steps[0].subagent_name, "SystemOps")
        self.assertIn("backup_files", plan_single.steps[0].allowed_tools)
        self.assertEqual(plan_single.planning_source, "hybrid")

        # 2. Two-step LLM plan (files: create backup + files: verify backup) -> collapses cleanly to 1 SystemOps step
        llm_split_files = json.dumps({
            "steps": [
                {
                    "title": "Create backup archive",
                    "description": backup_goal,
                    "role": "files",
                    "verification": "File exists and path is correct",
                },
                {
                    "title": "Verify backup",
                    "description": "Check that /tmp/x/backup.tar.gz contains the original file",
                    "role": "files",
                    "verification": "Contents are intact",
                },
            ]
        })
        plan_split = planner.create_plan(
            backup_goal,
            task_id="task-bk-split",
            inference_fn=lambda _p: llm_split_files,
            use_llm=True,
        )
        self.assertEqual(len(plan_split.steps), 1)
        self.assertEqual(plan_split.steps[0].subagent_role, "system")
        self.assertEqual(plan_split.steps[0].subagent_name, "SystemOps")
        self.assertIn("backup_files", plan_split.steps[0].allowed_tools)

        # 3. System update misrouted to role='code' -> overridden to role='system'
        upd_goal = "Run system update using apt upgrade"
        llm_upd_code = json.dumps({
            "steps": [{
                "title": "Run system update",
                "description": upd_goal,
                "role": "code",
                "verification": "System updated",
            }]
        })
        plan_upd = planner.create_plan(
            upd_goal,
            task_id="task-sys-upd",
            inference_fn=lambda _p: llm_upd_code,
            use_llm=True,
        )
        self.assertEqual(plan_upd.steps[0].subagent_role, "system")
        self.assertIn("run_system_update", plan_upd.steps[0].allowed_tools)

        # 4. Non-backup file move mentioning a filename 'backup.zip' remains 'files'
        sanitized_move, changed_move = planner._sanitize_step_roles([{
            "title": "Move backup.zip",
            "description": "Move backup.zip to Archives folder",
            "role": "files",
        }])
        self.assertFalse(changed_move)
        self.assertEqual(sanitized_move[0]["role"], "files")

    def test_comms_agent_draft_step_guides_turn2_send_chat_message_after_open_slack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            policy = SafetyPolicy()
            computer = FridayComputer(storage_root=str(root / "storage"), safety_policy=policy, headless=True)
            parser = ActionParser(computer, safety_policy=policy)
            auditor = DeterministicAuditor(default_work_dir=str(root))
            registry = SubAgentRegistry()
            builder = HermesPromptBuilder()

            # Verify CommsAgent specialist instructions explicitly guide send_chat_message directly
            comms_spec = registry.get("communications")
            self.assertIn("send_chat_message", comms_spec.instructions)
            self.assertIn("never stop after only opening the channel app", comms_spec.instructions)

            runner = SubAgentRunner(
                computer=computer,
                parser=parser,
                auditor=auditor,
                prompt_builder=builder,
                policy=policy,
                registry=registry,
                workspace_root=root,
            )

            step_desc = (
                "Save a draft Slack chat message for #engineering saying "
                "'Standup starts in 5 minutes' without sending it live."
            )
            step = PlanStep(
                id="step_1",
                index=0,
                title="Draft Slack chat message",
                description=step_desc,
                subagent_role="communications",
                subagent_name="CommsAgent",
                domain="messaging",
                allowed_tools=list(comms_spec.allowed_tools),
            )
            bb = SharedBlackboard(objective=step_desc, workspace_root=str(root))

            # Turn 1 calls open_slack; Turn 2 calls send_chat_message(..., draft_only=True); Turn 3 summarizes
            inf = _ScriptedInference([
                "<tool_call><function=open_slack><parameter=channel>#engineering</parameter></function></tool_call>",
                (
                    "<tool_call><function=send_chat_message>"
                    "<parameter=platform>slack</parameter>"
                    "<parameter=channel_or_contact>#engineering</parameter>"
                    "<parameter=message>Standup starts in 5 minutes</parameter>"
                    "<parameter=draft_only>true</parameter>"
                    "</function></tool_call>"
                ),
                "Saved draft Slack message for #engineering without sending it live.",
            ])

            res = runner.execute_step(
                step,
                task_id="task-comms-followup",
                blackboard=bb,
                inference_fn=inf,
                env_snapshot=EnvironmentSnapshot(work_dir=str(root)),
            )

            self.assertEqual(res.status, "done", res.summary)
            self.assertEqual(len(inf.calls), 3)
            # Turn 2 prompt MUST include the explicit follow-up cue, NOT generic completion cue
            turn2_prompt = inf.calls[1]["prompt"]
            self.assertIn("Channel opened, but the message draft has NOT been saved yet.", turn2_prompt)
            self.assertIn("send_chat_message(platform=..., channel_or_contact=..., message=..., draft_only=true)", turn2_prompt)
            self.assertNotIn("If the Step Instruction is now satisfied", turn2_prompt)

            # Turn 3 prompt MUST include normal VERIFIED completion cue after send_chat_message succeeded
            turn3_prompt = inf.calls[2]["prompt"]
            self.assertIn("Status: VERIFIED. If the Step Instruction is now satisfied", turn3_prompt)

            # Verified draft JSON must exist on disk with sent=False
            self.assertTrue(res.verified_facts.get("chat_drafted"))
            self.assertFalse(res.verified_facts.get("sent", True))
            draft_path = Path(str(res.verified_facts.get("draft_path", "")))
            self.assertTrue(draft_path.is_file(), f"Draft file missing: {draft_path}")
            payload = json.loads(draft_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["platform"], "slack")
            self.assertEqual(payload["channel_or_contact"], "#engineering")
            self.assertEqual(payload["message"], "Standup starts in 5 minutes")
            self.assertIs(payload["sent"], False)

            # Negative check: if model stops with plain text after open_slack (never calling send_chat_message),
            # SubAgentRunner MUST NOT mark the step done.
            step_bad = PlanStep(
                id="step_bad",
                index=0,
                title="Draft Slack chat message",
                description=step_desc,
                subagent_role="communications",
                subagent_name="CommsAgent",
                domain="messaging",
                allowed_tools=list(comms_spec.allowed_tools),
            )
            inf_bad = _ScriptedInference([
                "<tool_call><function=open_slack><parameter=channel>#engineering</parameter></function></tool_call>",
                "Draft saved to Slack #engineering.",
                "Draft saved to Slack #engineering.",
            ])
            res_bad = runner.execute_step(
                step_bad,
                task_id="task-comms-no-draft",
                blackboard=SharedBlackboard(objective=step_desc, workspace_root=str(root)),
                inference_fn=inf_bad,
                env_snapshot=EnvironmentSnapshot(work_dir=str(root)),
            )
            self.assertEqual(res_bad.status, "failed")
            self.assertFalse(res_bad.verified_facts.get("chat_drafted"))


if __name__ == "__main__":
    unittest.main()

"""
Unit & integration tests for Guide 01 (Sections 2.1, 2.2, 2.3 & 2.4 planner wiring):
1. Single-Pass ReAct Fast Path (`TaskPlanner.should_plan` & `planning_source="single_pass"`).
2. Quote-, bracket-, paren-, and argument-safe `_split_compound_clauses` (`task_01`, `budget.csv`, `resize (...)`).
3. GUI-widget pre-check (`task_07` Calendar form, `type ... into ... field`, `press enter`) -> `gui` (`visual`).
4. 5-capability consolidation (`workspace`, `web`, `personal`, `media`, `gui`) + full 11-role backward compat + `task_18` `edit_image` -> `workspace`.
5. Runtime `handoff_to_gui(target_window, goal, reason="")` + bounded dynamic visual step insertion in `FridayAgentLoop.run_planned`.
6. `invoke_inference` forwarding `json_schema` / `grammar` (and omitting when `None`), wired into `TaskPlanner.create_plan` and `replan_on_failure`.
"""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from friday_harness import (
    ActionParser,
    AgentEvent,
    AgentEventType,
    DeterministicAuditor,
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
    TaskPlan,
    TaskPlanner,
)
from friday_harness.subagents import invoke_inference


def _make_sample_png_b64(color=(30, 120, 220)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 36), color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _RecordingInference:
    """Scripted inference that records all kwargs (including json_schema & grammar)."""

    def __init__(self, text_replies: List[str], vision_replies: List[str] | None = None):
        self._text = list(text_replies)
        self._vision = list(vision_replies or [])
        self.calls: List[Dict[str, Any]] = []
        self.vision_calls: List[List[Dict[str, Any]]] = []

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        reply = self._text.pop(0) if self._text else "Done."
        return {"text": reply}

    def chat_vision(self, messages: List[Dict[str, Any]], max_tokens: int = 384) -> str:
        self.vision_calls.append(messages)
        return self._vision.pop(0) if self._vision else "```python\nagent.done()\n```"


class TestSinglePassFastPathAndClauseSplitting(unittest.TestCase):
    def test_should_plan_single_pass_for_budget_csv_and_single_capability_goals(self):
        # Acceptance Criterion 1: budget.csv append + sum -> False (single-pass, no split)
        budget_goal = "Update budget.csv by appending ['Chair','Office',250] and summing Cost"
        self.assertFalse(TaskPlanner.should_plan(budget_goal))
        self.assertEqual(TaskPlanner._split_compound_clauses(budget_goal), [budget_goal])

        # Other single-capability goals -> False
        for goal in (
            "Open Speak Now on Spotify",
            "Resize photo.png to 80x40",
            "Edit image photo.png to photo_small.png using resize (width=80, height=40)",
            "Check git status and commit",
        ):
            self.assertFalse(TaskPlanner.should_plan(goal), f"Expected should_plan=False for: {goal}")

        # Multi-domain or explicitly sequenced goals -> True
        for multi_goal in (
            "Search the web for Python 3.13 features, draft a markdown report, and email it to alice@example.com",
            "Check unread emails, draft a summary report, and add a todo",
            "Create folder /tmp/box; then move /tmp/a.txt to /tmp/box",
            "Open Firefox, then check unread emails",
        ):
            self.assertTrue(TaskPlanner.should_plan(multi_goal), f"Expected should_plan=True for: {multi_goal}")

    def test_single_pass_plan_skips_llm_and_preserves_verbatim_goal(self):
        reg = SubAgentRegistry(consolidated_roles=True)
        planner = TaskPlanner(registry=reg)
        llm_calls = {"n": 0}

        def _never_called(_prompt: str, **_kw: Any) -> str:
            llm_calls["n"] += 1
            return '{"steps": []}'

        budget_goal = "Update budget.csv by appending ['Chair','Office',250] and summing Cost"
        plan = planner.create_plan(
            budget_goal,
            task_id="task-sp-budget",
            inference_fn=_never_called,
            use_llm=True,
        )
        self.assertEqual(llm_calls["n"], 0)
        self.assertEqual(plan.planning_source, "single_pass")
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].description, budget_goal)
        self.assertEqual(plan.steps[0].subagent_role, "workspace")

    def test_task_01_keeps_subject_and_body_intact_and_arg_continuations_unsplit(self):
        # Acceptance Criterion 2: subject and body remain intact in the same email step
        goal = "Check unread emails in Inbox and draft an email to a@b.com with subject 'S' and body 'B'"
        clauses = TaskPlanner._split_compound_clauses(goal)
        self.assertEqual(len(clauses), 2)
        self.assertIn("subject 'S'", clauses[1])
        self.assertIn("body 'B'", clauses[1])

        # With single-pass (consolidated): single personal step keeps full verbatim goal
        self.assertFalse(TaskPlanner.should_plan(goal))
        cons_planner = TaskPlanner(registry=SubAgentRegistry(consolidated_roles=True))
        cons_plan = cons_planner.create_plan(goal, task_id="task-01-cons", use_llm=False)
        self.assertEqual(cons_plan.planning_source, "single_pass")
        self.assertEqual(len(cons_plan.steps), 1)
        self.assertEqual(cons_plan.steps[0].subagent_role, "personal")
        self.assertIn("subject 'S'", cons_plan.steps[0].description)
        self.assertIn("body 'B'", cons_plan.steps[0].description)

        # With legacy deterministic planner: 2 email steps, subject+body intact in step 2
        legacy_planner = TaskPlanner()
        det_plan = legacy_planner.create_plan(goal, task_id="task-01-legacy", use_llm=False)
        self.assertEqual([s.subagent_role for s in det_plan.steps], ["email", "email"])
        self.assertIn("subject 'S'", det_plan.steps[1].description)
        self.assertIn("body 'B'", det_plan.steps[1].description)

        # Prepositional / parenthesized / key=value continuations never split
        for intact_goal in (
            "Edit image photo.png to photo_small.png using resize (width=80, height=40)",
            "Edit image photo.png to photo_small.png with width=80 and height=40",
            "Draft an email to a@b.com with subject 'S' and the body 'Review slides'",
            "Update data.csv by filtering active rows and counting totals",
        ):
            self.assertEqual(
                TaskPlanner._split_compound_clauses(intact_goal),
                [intact_goal],
                f"Unexpected split for: {intact_goal}",
            )


class TestGuiWidgetPreCheckAndCapabilityConsolidation(unittest.TestCase):
    def test_gui_widget_precheck_resolves_calendar_ui_and_typing_to_visual_gui(self):
        # Acceptance Criterion 3: explicit UI widget manipulation -> gui (visual), NOT calendar/personal
        cal_goal = (
            "Open Calendar, click Event Title Input and type 'Architecture Review', "
            "click Date Input and type '2026-11-17', then click Save Event Button."
        )
        for consolidated in (False, True):
            reg = SubAgentRegistry(consolidated_roles=consolidated)
            planner = TaskPlanner(registry=reg)
            plan = planner.create_plan(cal_goal, task_id=f"task-07-{consolidated}", use_llm=True)
            self.assertEqual(len(plan.steps), 1)
            self.assertEqual(plan.steps[0].subagent_role, "gui")
            self.assertEqual(plan.steps[0].execution_mode, "visual")
            self.assertEqual(plan.steps[0].description, cal_goal)

        # Also test `type ... into ... field` and `press enter` without explicit `click`
        type_goal = "Type 'Architecture Review' into the Event Title field and press enter"
        self.assertTrue(TaskPlanner._is_cohesive_visual_gui_goal(type_goal))
        self.assertFalse(TaskPlanner.should_plan(type_goal))
        plan_type = TaskPlanner(registry=SubAgentRegistry(consolidated_roles=True)).create_plan(
            type_goal, task_id="task-type-field", use_llm=False
        )
        self.assertEqual(plan_type.steps[0].subagent_role, "gui")
        self.assertEqual(plan_type.steps[0].execution_mode, "visual")

    def test_consolidated_registry_5_roles_backward_compat_and_task_18_edit_image(self):
        # Default registry stays 11 legacy specs (100% backward compat)
        legacy_reg = SubAgentRegistry()
        self.assertEqual(len(legacy_reg.list_specs()), 11)

        # Consolidated registry has 5 orthogonal capabilities
        reg = SubAgentRegistry(consolidated_roles=True)
        specs = reg.list_specs()
        self.assertEqual(len(specs), 5)
        self.assertEqual({s.role for s in specs}, {"workspace", "web", "personal", "media", "gui"})

        # All 11 legacy roles still resolve cleanly via get() without KeyError
        expected_map = {
            "files": "workspace",
            "code": "workspace",
            "documents": "workspace",
            "system": "workspace",
            "browser": "web",
            "email": "personal",
            "calendar": "personal",
            "communications": "personal",
            "daily_ops": "personal",
            "media": "media",
            "gui": "gui",
        }
        for legacy_role, canonical in expected_map.items():
            self.assertEqual(reg.get(legacy_role).role, canonical)

        # Acceptance Criterion 4: task_18 edit_image resolves to workspace (with edit_image in scope), NOT gui
        img_goal = "Edit image photo.png to photo_small.png using resize (width=80, height=40)"
        resolved = reg.resolve_role("", text=img_goal)
        self.assertEqual(resolved.role, "workspace")
        self.assertIn("edit_image", resolved.allowed_tools)

        planner = TaskPlanner(registry=reg)
        plan = planner.create_plan(img_goal, task_id="task-18-cons", use_llm=False)
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].subagent_role, "workspace")
        self.assertIn("edit_image", plan.steps[0].allowed_tools)
        self.assertEqual(plan.steps[0].execution_mode, "tool")


class TestHandoffToGuiAndBoundedLoop(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.policy = SafetyPolicy()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_handoff_to_gui_tool_splices_visual_step_and_completes_end_to_end(self):
        # Acceptance Criterion 5: handoff_to_gui dynamically appends a visual step and executes it
        inf = _RecordingInference(
            text_replies=[
                "<tool_call><function=handoff_to_gui>"
                "<parameter=target_window>Spotify</parameter>"
                "<parameter=goal>Click Play next to Speak Now</parameter>"
                "<parameter=reason>Web player requires clicking Play button</parameter>"
                "</function></tool_call>",
            ],
            vision_replies=[
                "```python\nagent.click(420, 260)\n```",
                "```python\nagent.done()\n```",
            ],
        )
        img_b64 = _make_sample_png_b64()
        clicked = {"ok": False}

        def _vis_exec(action_str: str):
            if "click" in action_str:
                clicked["ok"] = True
                return True, "Playing Speak Now on Spotify"
            return True, "OK"

        events: List[AgentEvent] = []
        reg = SubAgentRegistry(consolidated_roles=True)
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            "Play Speak Now on Spotify",
            inference_fn=inf,
            on_event=events.append,
            workspace_root=self.root,
            llm_planning=True,
            registry=reg,
            task_id="task-handoff-e2e",
            visual_capture_fn=lambda: (img_b64, "Spotify", 1024, 576),
            visual_execute_fn=_vis_exec,
            visual_verify_fn=lambda: (clicked["ok"], "Playback started"),
            enable_visual_handoff=True,
        )

        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertIn('"name": "handoff_to_gui"', inf.calls[0]["prompt"])
        self.assertTrue(clicked["ok"])
        self.assertEqual(res["plan"]["planning_source"], "single_pass")
        self.assertEqual([s["id"] for s in res["plan"]["steps"]], ["step_1", "step_1_vis"])
        self.assertEqual(res["plan"]["steps"][0]["subagent_role"], "media")
        self.assertEqual(res["plan"]["steps"][1]["subagent_role"], "gui")
        self.assertEqual(res["plan"]["steps"][1]["execution_mode"], "visual")
        self.assertIn("Spotify", res["plan"]["steps"][1]["description"])
        self.assertIn("Click Play next to Speak Now", res["plan"]["steps"][1]["description"])

        # Event trace integrity preserved for handoff_to_gui
        started_traces = [e.trace_id for e in events if e.event_type == AgentEventType.TOOL_STARTED]
        finished_traces = [e.trace_id for e in events if e.event_type == AgentEventType.TOOL_FINISHED]
        audit_traces = [e.trace_id for e in events if e.event_type == AgentEventType.AUDIT_RESULT]
        self.assertEqual(started_traces, finished_traces)
        self.assertEqual(started_traces, audit_traces)

    def test_handoff_to_gui_is_bounded_and_gui_cannot_handoff_to_gui(self):
        reg = SubAgentRegistry(consolidated_roles=True)
        media_spec = reg.get("media")
        step_1 = PlanStep(
            id="step_1",
            index=0,
            title="Play music",
            description="Open Spotify",
            subagent_role=media_spec.role,
            subagent_name=media_spec.name,
            domain=media_spec.primary_domain,
            allowed_tools=list(media_spec.allowed_tools),
        )
        plan = TaskPlan(task_id="t-bound", objective="Open Spotify", steps=[step_1])
        res_handoff = SubAgentStepResult(
            step_id="step_1",
            subagent_role="media",
            subagent_name="MediaAgent",
            status="done",
            verified_facts={
                "needs_visual_handoff": True,
                "gui_handoff": {"target_window": "Spotify", "goal": "Click Play", "reason": "UI needed"},
            },
        )
        spliced_ids = set()
        first = FridayAgentLoop._maybe_splice_visual_handoff(plan, step_1, res_handoff, reg, spliced_ids)
        self.assertIsNotNone(first)
        self.assertEqual(first.id, "step_1_vis")
        self.assertEqual(first.execution_mode, "visual")

        # Second handoff on same root step is refused
        second = FridayAgentLoop._maybe_splice_visual_handoff(plan, step_1, res_handoff, reg, spliced_ids)
        self.assertIsNone(second)

        # GUI step attempting to hand off to GUI again is refused
        gui_res = SubAgentStepResult(
            step_id="step_1_vis",
            subagent_role="gui",
            subagent_name="DesktopGUI",
            status="done",
            verified_facts={"needs_visual_handoff": True, "gui_handoff": {"target_window": "Spotify", "goal": "Loop"}},
        )
        third = FridayAgentLoop._maybe_splice_visual_handoff(plan, first, gui_res, reg, spliced_ids)
        self.assertIsNone(third)
        self.assertEqual(len(plan.steps), 2)

        # SubAgentRunner also blocks a gui step from calling handoff_to_gui directly
        runner = SubAgentRunner(
            computer=self.computer,
            parser=ActionParser(self.computer, safety_policy=self.policy),
            auditor=self.auditor,
            prompt_builder=HermesPromptBuilder(),
            policy=self.policy,
            registry=reg,
            workspace_root=self.root,
        )
        gui_spec = reg.get("gui")
        gui_step = PlanStep(
            id="step_g",
            index=0,
            title="Click button",
            description="Click Play",
            subagent_role=gui_spec.role,
            subagent_name=gui_spec.name,
            domain=gui_spec.primary_domain,
            allowed_tools=list(gui_spec.allowed_tools),
        )
        inf_bad = _RecordingInference([
            "<tool_call><function=handoff_to_gui><parameter=target_window>App</parameter><parameter=goal>Loop</parameter></function></tool_call>",
            "<tool_call><function=handoff_to_gui><parameter=target_window>App</parameter><parameter=goal>Loop</parameter></function></tool_call>",
            "<tool_call><function=handoff_to_gui><parameter=target_window>App</parameter><parameter=goal>Loop</parameter></function></tool_call>",
        ])
        out = runner.execute_step(gui_step, task_id="t-gui-deny", blackboard=SharedBlackboard("Click Play"), inference_fn=inf_bad)
        self.assertEqual(out.status, "failed")
        self.assertTrue(any("outside allowed scope" in str(e.get("audit_reason", "")) for e in out.tool_history))


class TestInvokeInferenceAndPlannerSchemaWiring(unittest.TestCase):
    def test_invoke_inference_forwards_json_schema_and_grammar_and_omits_none(self):
        # Acceptance Criterion 6: forwards json_schema / grammar when provided, omits when None
        rec = _RecordingInference(["{}", "{}", "{}"])
        sample_schema = {"type": "object", "properties": {"steps": {"type": "array"}}}
        sample_grammar = 'root ::= "ok"'

        invoke_inference(rec, "p1", json_schema=sample_schema)
        self.assertEqual(rec.calls[0]["kwargs"].get("json_schema"), sample_schema)
        self.assertNotIn("grammar", rec.calls[0]["kwargs"])

        invoke_inference(rec, "p2", grammar=sample_grammar)
        self.assertEqual(rec.calls[1]["kwargs"].get("grammar"), sample_grammar)
        self.assertNotIn("json_schema", rec.calls[1]["kwargs"])

        invoke_inference(rec, "p3")
        self.assertNotIn("json_schema", rec.calls[2]["kwargs"])
        self.assertNotIn("grammar", rec.calls[2]["kwargs"])

    def test_planner_create_plan_and_replan_pass_json_schema(self):
        reg = SubAgentRegistry(consolidated_roles=True)
        planner = TaskPlanner(registry=reg)

        plan_json = json.dumps({
            "steps": [
                {"title": "Search docs", "description": "Search the web for Python asyncio", "role": "web"},
                {"title": "Draft report", "description": "Draft a markdown report /tmp/r.md", "role": "workspace"},
            ]
        })
        replan_json = json.dumps({
            "steps": [
                {"title": "Retry search", "description": "Search Python asyncio documentation", "role": "web"}
            ]
        })
        rec = _RecordingInference([plan_json, replan_json])

        plan = planner.create_plan(
            "Search the web for Python asyncio, then draft a markdown report /tmp/r.md",
            task_id="t-schema",
            inference_fn=rec,
            use_llm=True,
        )
        self.assertEqual(len(rec.calls), 1)
        schema_plan = rec.calls[0]["kwargs"].get("json_schema")
        self.assertIsInstance(schema_plan, dict)
        role_enum = schema_plan["properties"]["steps"]["items"]["properties"]["role"]["enum"]
        self.assertEqual(set(role_enum), {"workspace", "web", "personal", "media", "gui"})

        plan.steps[0].status = PlanStepStatus.FAILED
        replanned = planner.replan_on_failure(
            plan,
            plan.steps[0],
            "Search failed",
            SharedBlackboard(objective=plan.objective),
            inference_fn=rec,
            use_llm=True,
        )
        self.assertIsNotNone(replanned)
        self.assertEqual(len(rec.calls), 2)
        schema_replan = rec.calls[1]["kwargs"].get("json_schema")
        self.assertIsInstance(schema_replan, dict)
        self.assertEqual(schema_replan["properties"]["steps"]["maxItems"], 2)


if __name__ == "__main__":
    unittest.main()

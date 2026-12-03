from pathlib import Path

from friday_harness import EnvironmentSnapshot, HermesPromptBuilder, SubAgentRegistry, TaskPlanner
from friday_harness.role_prompts import load_role_prompt


def test_planner_and_gui_use_profiles_in_system_turn():
    prompt = TaskPlanner()._build_llm_planner_prompt("Open Files", EnvironmentSnapshot())
    assert prompt.startswith("<|im_start|>system\n" + load_role_prompt("Orchestrator"))
    for fmt in ("xml", "python"):
        messages = HermesPromptBuilder.build_visual_gui_messages("Open Files", 800, 600, tool_format=fmt)
        assert messages[0]["role"] == "system"
        assert messages[0]["content"].startswith(load_role_prompt("ComputerAgent"))


def test_assignable_role_aliases_and_resources():
    registry = SubAgentRegistry()
    for alias, profile in (("Helper", "Helper"), ("Coder", "SoftwareEngineer"), ("ComputerAgent", "ComputerAgent")):
        assert registry.resolve_role(alias).instructions == load_role_prompt(profile)
    folder = Path(__file__).resolve().parents[1] / "friday_harness" / "roles"
    contents = {p.read_text(encoding="utf-8").strip() for p in folder.glob("*.md")}
    for mode in (False, True):
        for spec in SubAgentRegistry(consolidated_roles=mode).list_specs():
            assert spec.instructions and spec.instructions in contents


def test_literal_path_action_skips_planner_inference_but_preserves_explicit_override():
    planner = TaskPlanner()
    calls = []

    def plan_response(prompt, **kwargs):
        calls.append(prompt)
        return '{"steps":[{"title":"Create folder","description":"Create folder /tmp/work","role":"files"}]}'

    goal = "Create folder /tmp/calendar"
    direct = planner.create_plan(goal, task_id="direct", inference_fn=plan_response)
    assert direct.planning_source == "single_pass" and not calls
    assert direct.steps[0].subagent_role == "files"
    planner.create_plan(goal, task_id="forced", inference_fn=plan_response, single_pass_fast_path=False)
    assert len(calls) == 1
    planner.create_plan(goal + " then add a todo", task_id="multi", inference_fn=plan_response)
    assert len(calls) == 2

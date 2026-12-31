"""Offline checks for the locked Docked SFT schema and planning rubric."""
import json

import pytest

from friday_harness.runtime.docked_plan import PLAN_GRAMMAR, parse_plan, planner_messages
from scripts.benchmark_planner import compact_inputs, score


@pytest.mark.parametrize("goals", [[], ["Open Clock"], ["Open Maps", "Find San José in Maps"]])
def test_planner_training_parity(goals):
    messages = planner_messages("Example request", goals)
    inputs = compact_inputs(messages[1]["content"])
    assert inputs.system_prompt == messages[0]["content"]
    assert inputs.grammar == PLAN_GRAMMAR
    assert inputs.text.endswith("<think></think>")
    assert messages[-1]["thinking"] == ""
    assert parse_plan(messages[-1]["content"]) == goals


@pytest.mark.parametrize("bad", [
    "DIRECT", "{}", '[""]', '["Open", "open"]', '["<tool_call>"]', '["Goal", 5]',
    json.dumps(["x" * 97]), json.dumps([f"step{i}" for i in range(17)]), '["incomplete"',
])
def test_invalid_plans_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_plan(bad)


def test_rubric_checks_order_and_state():
    steps = ["Open Spotify", "Play Michael Jackson on Spotify"]
    assert score("compact", "music", json.dumps(steps))
    assert not score("compact", "music", json.dumps(steps[::-1]))
    assert not score("compact", "running", json.dumps(steps))
    assert score("compact", "running", json.dumps(steps[1:]))
    assert score("compact", "missing", "[]")
    assert not score("compact", "missing", "DIRECT")
    assert score("six", "music", '["apps: Open Spotify", "gui: Play Michael Jackson"]')
    assert not score("three", "music", '["apps: Open Spotify", "gui: Play Michael Jackson"]')


@pytest.mark.parametrize("profile,role", [("three", "desktop"), ("six", "apps")])
def test_compact_roles(profile, role):
    inputs = compact_inputs("Open Calculator.", profile)
    assert f'"{role}: "' in inputs.grammar
    assert score("compact_" + profile, "simple", json.dumps([role + ": Open Calculator"]))
    assert not score("compact_" + profile, "simple", '["Open Calculator"]')

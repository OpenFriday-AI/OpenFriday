"""Exercise Docked planning on the real runtime with no desktop or network operations."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from friday_bridge.omni_adapter import FakeOmniAdapter
from friday_harness.runtime.docked_plan import PLAN_CATEGORY
from friday_harness.runtime.service import FridayRuntimeService

OPEN = "<tool_call><function=open_app><parameter=app_name>Spotify</parameter></function></tool_call>"
READ = "<tool_call><function=read_file><parameter=path>notes.txt</parameter></function></tool_call>"
MUSIC = "Play Michael Jackson on Spotify"
PLAN = '["Open Spotify", "Play Michael Jackson on Spotify"]'


def run_turn(tmp_path, request, responses, *, verified=True, mode="auto", tools=None):
    seen, streamed = [], []

    def generate(inputs, *args):
        seen.append(inputs)
        return [responses.pop(0)]

    async def run():
        service = FridayRuntimeService(
            adapter=FakeOmniAdapter(response_fn=generate, token_delay_sec=0),
            memory_db_path=tmp_path / "bench.db", enable_mcp=False, enable_knowledge_tools=False,
            docked_planning=mode,
        )
        result = SimpleNamespace(executed=True, success=True, verified=verified,
                                 untrusted_summary="Observation from the tool")
        service.tool_executor.execute = AsyncMock(return_value=result)
        service.turn_runner.persist_episodic_outcomes = False
        await service.runtime.start()
        try:
            turn = await service.turn_runner.run(
                task_id="test", text=request, on_token=streamed.append, tool_names=tools,
                history=[("earlier request", "earlier answer")],
            )
            return turn, seen, streamed, service.tool_executor.execute.await_count
        finally:
            await service.runtime.shutdown()

    return asyncio.run(run())


def test_music_plan(tmp_path):
    result, seen, streamed, calls = run_turn(tmp_path, MUSIC, [PLAN, OPEN, "Playback isn't verified."])
    assert result.status == "completed" and calls == 1
    assert seen[0].metadata["phase"] == PLAN_CATEGORY
    assert "earlier request" not in seen[0].text
    assert "Current goal 1/2: Open Spotify" in seen[1].text
    assert "Current goal 2/2: Play Michael Jackson" in seen[2].text
    assert "Observation from the tool" in seen[2].text
    assert "bash" not in seen[1].metadata["selected_tools"]
    assert streamed == [result.text]


def test_switch_profiles(tmp_path):
    result, seen, _, calls = run_turn(tmp_path, "Read notes.txt and summarize it",
                                      ['["Read notes.txt", "Summarize the notes"]', READ, "Summary."])
    assert result.status == "completed" and calls == 1
    assert [item.metadata["executor_profile"] for item in seen[1:]] == ["workspace", "research"]


@pytest.mark.parametrize("plan", ["bad", '["Open Spotify"', '["A","A"]', OPEN])
def test_invalid_plans_never_dispatch(tmp_path, plan):
    result, seen, streamed, calls = run_turn(tmp_path, MUSIC, [plan])
    assert result.status == "failed" and len(seen) == 1 and not streamed and not calls


def test_clarification_and_bypass(tmp_path):
    result, seen, streamed, calls = run_turn(tmp_path, MUSIC, ["[]"])
    assert result.status == "completed" and "?" in result.text and streamed == [result.text] and not calls
    for mode, prompt in (("off", MUSIC), ("auto", "Open Calculator")):
        result, seen, _, calls = run_turn(tmp_path, prompt, ["Ready"], mode=mode)
        assert len(seen) == 1 and "planner" not in result.metadata and not calls


def test_scope_and_verification(tmp_path):
    result, _, _, calls = run_turn(tmp_path, MUSIC, [PLAN, OPEN], tools=["click"])
    assert result.status == "failed" and not calls
    result, seen, _, calls = run_turn(tmp_path, MUSIC, [PLAN, OPEN, "Done"], verified=False)
    assert result.status == "failed" and calls == 1
    assert "Current goal 1/2" in seen[-1].text


def test_wrong_target_cannot_satisfy_prerequisite(tmp_path):
    result, seen, _, _ = run_turn(tmp_path, MUSIC, [PLAN, OPEN.replace("Spotify", "Calendar"), "Done"])
    assert result.status == "failed"
    assert "Current goal 1/2" in seen[-1].text


def test_one_goal_keeps_original_request(tmp_path):
    result, seen, _, _ = run_turn(tmp_path, "Spotify is already open. " + MUSIC,
                                  ['["Play Michael Jackson on Spotify"]', "I cannot verify playback."])
    assert result.status == "completed"
    assert len(seen) == 2
    assert "Spotify is already open" in seen[-1].text
    assert seen[-1].metadata["goal_count"] == 1

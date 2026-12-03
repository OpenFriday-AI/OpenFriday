"""Regression replays for scoped media execution and terminal state."""

from __future__ import annotations

import base64
from io import BytesIO
import json
import threading
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from friday_harness.agent_loop import FridayAgentLoop
from friday_harness.computer import FridayComputer
from friday_harness.events import AgentEventType
from friday_harness.grounding import detect_spotify_play_button
from friday_harness.planner import TaskPlanner
from friday_harness.playback import PlaybackState, PlaybackTarget, observe_players
from friday_harness.safety import RiskTier, SafetyDecision, SafetyPolicy
from friday_harness.subagents import SharedBlackboard

SPOTIFY_REQUEST = "Play BTS on Spotify"
OPEN_SPOTIFY = "<tool_call><function=open_spotify><parameter=query>BTS</parameter></function></tool_call>"
LOOKUP_REFERENCE = "<tool_call><function=find_files><parameter=pattern>*private_reference*</parameter></function></tool_call>"
FIRST_CLICK = "agent.click(832, 173)"
SECOND_CLICK = "agent.click(832, 174)"


def visual_reply(action):
    return f"```python\n{action}\n```"


def player(service="spotify", title="Dynamite", artist="BTS", status="Playing", url=""):
    return {
        "service": f"org.mpris.MediaPlayer2.{service}", "status": status,
        "title": title, "artist": artist, "url": url,
    }


def frame(playing=False, x=520):
    image = Image.new("RGB", (1024, 576), "#121212")
    draw = ImageDraw.Draw(image)
    draw.ellipse((x - 15, 223, x + 15, 253), fill=(30, 215, 96))
    if playing:
        draw.rectangle((x - 5, 231, x - 2, 245), fill="#121212")
        draw.rectangle((x + 2, 231, x + 5, 245), fill="#121212")
    else:
        draw.polygon([(x - 4, 231), (x - 4, 245), (x + 8, 238)], fill="#121212")
    output = BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    computer = FridayComputer(storage_root=str(tmp_path), headless=True)
    browser_open = Mock(return_value={"success": True})
    monkeypatch.setattr(computer.browser, "open", browser_open)
    monkeypatch.setattr(computer.os, "focus_window", Mock(return_value=True))
    monkeypatch.setattr(computer.os, "get_active_window", lambda: {"title": "Spotify Search"})
    files = Mock(side_effect=AssertionError("Media request attempted a filesystem lookup"))
    monkeypatch.setattr(computer, "find_files", files)
    loop = FridayAgentLoop(computer=computer, inference=None, workspace_root=tmp_path)
    monkeypatch.setattr(loop, "_PLAYBACK_VERIFY_SECONDS", 0.015)
    monkeypatch.setattr(loop, "_PLAYBACK_POLL_SECONDS", 0.001)
    return computer, loop, browser_open, files


def snapshot():
    return frame(), "Spotify Search", 1024, 576


def test_delayed_playback_skips_near_duplicate_and_protects_terminal_state(desktop, tmp_path):
    _, loop, browser, files = desktop
    actions = []
    events = []
    checks = 0

    def verify():
        nonlocal checks
        if actions:
            checks += 1
        return checks >= 3

    def execute(action):
        actions.append(action)
        return True, "Click dispatched"

    generate = Mock(spec=lambda prompt: None, side_effect=[OPEN_SPOTIFY, LOOKUP_REFERENCE])
    vision = Mock(side_effect=[visual_reply(FIRST_CLICK), visual_reply(SECOND_CLICK), visual_reply("agent.done()")])
    result = loop.run_planned(
        SPOTIFY_REQUEST, inference_fn=generate, on_event=events.append, run_dir=tmp_path / "trace",
        visual_capture_fn=snapshot, visual_execute_fn=execute, visual_verify_fn=verify, vlm_callable=vision,
    )

    assert result["status"] == "complete"
    assert actions == [FIRST_CLICK]
    assert checks >= 3
    browser.assert_called_once()
    generate.assert_called_once()
    vision.assert_called_once()
    files.assert_not_called()
    playback = [e for e in events if e.event_type == AgentEventType.PLAYBACK_STATE]
    assert [e.payload["stage"] for e in playback] == ["native_result", "proposed", "dispatched", "verified", "finished"]
    assert all(e.payload["plan_version"] == 2 for e in playback[1:])
    assert playback[0].payload["dispatches"] == 0
    assert events[-1].event_type == AgentEventType.TASK_FINISHED


def test_retry_exhaustion_does_not_dispatch_recovery_lookup(desktop):
    _, loop, _, files = desktop
    generate = Mock(spec=lambda prompt: None, side_effect=[OPEN_SPOTIFY, LOOKUP_REFERENCE])
    vision = Mock(side_effect=[visual_reply("agent.open('Files')")] * 4)
    execute = Mock()

    result = loop.run_planned(
        SPOTIFY_REQUEST, inference_fn=generate,
        visual_capture_fn=snapshot, visual_execute_fn=execute, vlm_callable=vision,
    )

    assert result["status"] == "incomplete"
    assert "Retry budget exceeded" in result["final_response"]
    assert [step["id"] for step in result["plan"]["steps"]] == ["step_1", "step_1_vis"]
    assert vision.call_count == 4
    generate.assert_called_once()
    execute.assert_not_called()
    files.assert_not_called()


def test_double_click_alias_is_rejected_before_dispatch(desktop):
    _, loop, _, _ = desktop
    execute = Mock(return_value=(True, "Click dispatched"))
    vision = Mock(side_effect=[
        visual_reply("agent.click(832, 173, num_clicks=2)"),
        visual_reply(FIRST_CLICK),
    ])
    result = loop.run_visual_gui_task(
        SPOTIFY_REQUEST, capture_fn=snapshot, execute_fn=execute, vlm_callable=vision,
        verify_fn=lambda: bool(execute.call_count),
    )

    assert result["status"] == "complete"
    execute.assert_called_once_with(FIRST_CLICK)


def test_ambiguous_click_is_never_reissued(desktop):
    _, loop, _, files = desktop
    generate = Mock(spec=lambda prompt: None, side_effect=[OPEN_SPOTIFY, LOOKUP_REFERENCE])
    vision = Mock(side_effect=[visual_reply(FIRST_CLICK), visual_reply(SECOND_CLICK)])
    execute = Mock(return_value=(True, "Click dispatched"))

    result = loop.run_planned(
        SPOTIFY_REQUEST, inference_fn=generate, visual_capture_fn=snapshot,
        visual_execute_fn=execute, visual_verify_fn=lambda: False, vlm_callable=vision,
        verify_with_subagent=True,
    )

    assert result["status"] == "incomplete"
    assert "Could not confirm playback" in result["final_response"]
    execute.assert_called_once_with(FIRST_CLICK)
    generate.assert_called_once()
    vision.assert_called_once()
    files.assert_not_called()


def test_paused_state_allows_one_regrounded_repair(desktop, monkeypatch):
    computer, loop, _, _ = desktop
    target = PlaybackTarget("spotify", "BTS")
    clicks = []
    snapshots = 0

    def capture():
        nonlocal snapshots
        snapshots += 1
        return frame(x=520 + snapshots), "BTS on Spotify", 1024, 576

    def click(x, y, **_):
        clicks.append((x, y))
        return {"success": True}

    def observe(target, **_):
        return observe_players(target, [player(status="Playing" if len(clicks) == 2 else "Paused")])

    monkeypatch.setattr(computer, "click", click)
    monkeypatch.setattr(computer, "observe_playback", observe)
    vision = Mock(side_effect=AssertionError("Expected a grounded Play control"))
    result = loop.run_visual_gui_task(
        SPOTIFY_REQUEST, playback_target=target, capture_fn=capture, vlm_callable=vision,
    )

    assert result["status"] == "complete"
    assert clicks == [(521, 238), (522, 238)]
    assert snapshots == 2
    vision.assert_not_called()


def test_green_pause_control_cannot_be_a_repair(desktop, monkeypatch):
    computer, loop, _, _ = desktop
    click = Mock(return_value={"success": True})
    monkeypatch.setattr(computer, "click", click)
    monkeypatch.setattr(computer, "observe_playback", lambda target, **_: observe_players(target, [player(status="Paused")]))

    def capture():
        return frame(playing=bool(click.call_count)), "BTS on Spotify", 1024, 576

    assert detect_spotify_play_button(frame(playing=True)) is None
    result = loop.run_visual_gui_task(SPOTIFY_REQUEST, capture_fn=capture, vlm_callable=Mock())

    assert result["failure_category"] == "unconfirmed_effect"
    click.assert_called_once()


def test_verified_already_playing_has_no_ui_side_effects(tmp_path, monkeypatch):
    computer = FridayComputer(storage_root=str(tmp_path), headless=False)
    monkeypatch.setattr(computer.os, "get_mpris_players", lambda **_: [player()])
    open_page, open_uri, play = Mock(), Mock(), Mock()
    monkeypatch.setattr(computer.browser, "open", open_page)
    monkeypatch.setattr(computer.os, "mpris_open_uri", open_uri)
    monkeypatch.setattr(computer.os, "play_media", play)
    capture = Mock()
    loop = FridayAgentLoop(computer=computer, inference=Mock(spec=lambda prompt: None, return_value=OPEN_SPOTIFY), workspace_root=tmp_path)

    result = loop.run_planned(SPOTIFY_REQUEST, visual_capture_fn=capture)

    assert result["status"] == "complete"
    assert result["verified_facts"]["playback_evidence"] == "mpris"
    for mutation in (open_page, open_uri, play, capture):
        mutation.assert_not_called()


@pytest.mark.parametrize(("target", "now_playing", "expected"), [
    (PlaybackTarget("spotify", "BTS"), player(service="vlc"), PlaybackState.UNAVAILABLE),
    (PlaybackTarget("spotify", "BTS"), player(artist="BTS Tribute Band", title="Dynamite"), PlaybackState.MISMATCH),
    (PlaybackTarget("spotify", "BTS"), player(artist="The Beatles"), PlaybackState.MISMATCH),
    (PlaybackTarget("spotify", "BTS"), player(service="firefox", url="https://open.spotify.com/track/123"), PlaybackState.PLAYING),
    (PlaybackTarget("spotify", "BTS"), player(service="firefox", url="https://open.spotify.com.example.invalid/"), PlaybackState.UNAVAILABLE),
    (PlaybackTarget("youtube", "asyncio"), player(service="chromium", title="Python asyncio tutorial", url="https://www.youtube.com/watch?v=123"), PlaybackState.PLAYING),
])
def test_playback_requires_player_and_content(target, now_playing, expected):
    assert observe_players(target, [now_playing]).state == expected


def test_replanner_rejects_new_capability(desktop):
    planner = TaskPlanner()
    plan = planner.create_plan("Open Speak Now on Spotify", task_id="recovery", use_llm=False)
    replanner = Mock(spec=lambda prompt: None, return_value=json.dumps({"steps": [
        {"title": "Use Private Reference Data", "description": "Search private reference files", "role": "files"},
    ]}))
    result = planner.replan_on_failure(
        plan, plan.steps[0], "Retry budget exceeded", SharedBlackboard(plan.objective),
        inference_fn=replanner, use_llm=True,
    )

    assert result is None
    assert len(plan.steps) == 1
    replanner.assert_called_once()


def test_explicit_file_step_runs_after_playback(desktop, tmp_path, monkeypatch):
    computer, loop, _, _ = desktop
    (tmp_path / "requested.txt").write_text("fixture")
    original_list = computer.list_files
    list_files = Mock(wraps=original_list)
    monkeypatch.setattr(computer, "list_files", list_files)
    generate = Mock(spec=lambda prompt: None, side_effect=[
        OPEN_SPOTIFY,
        f"<tool_call><function=list_files><parameter=path>{tmp_path}</parameter></tool_call>",
        "Listed the requested directory.",
    ])
    played = threading.Event()

    def execute(_action):
        played.set()
        return True, "Click dispatched"

    result = loop.run_planned(
        f"{SPOTIFY_REQUEST}, then list files in {tmp_path}", inference_fn=generate,
        visual_capture_fn=snapshot, visual_execute_fn=execute, visual_verify_fn=played.is_set,
        vlm_callable=lambda _: visual_reply(FIRST_CLICK),
    )

    assert result["status"] == "complete", result["final_response"]
    assert len(result["plan"]["steps"]) == 3
    list_files.assert_called_once()


@pytest.mark.parametrize("deny", [False, True])
def test_cancel_or_deny_prevents_further_dispatch(desktop, deny):
    _, loop, _, files = desktop
    abort = threading.Event()

    class RejectClick(SafetyPolicy):
        def authorize(self, name, args, **kwargs):
            if name == "click":
                return SafetyDecision(False, RiskTier.EXTERNAL_OR_HIGH_RISK, "Approval denied", requires_confirmation=True)
            return super().authorize(name, args, **kwargs)

    def execute(action):
        abort.set()
        return True, "Click dispatched"

    action = Mock(side_effect=execute)
    generate = Mock(spec=lambda prompt: None, side_effect=[OPEN_SPOTIFY, LOOKUP_REFERENCE])
    result = loop.run_planned(
        SPOTIFY_REQUEST, inference_fn=generate, abort_event=abort,
        safety_policy=RejectClick() if deny else None,
        visual_capture_fn=snapshot, visual_execute_fn=action, visual_verify_fn=lambda: False,
        vlm_callable=lambda _: visual_reply(FIRST_CLICK),
    )
    assert result["status"] == ("blocked" if deny else "cancelled")
    assert action.call_count == (0 if deny else 1)
    generate.assert_called_once()
    files.assert_not_called()


def test_audited_timer_starts_once(desktop, monkeypatch):
    computer, loop, _, _ = desktop
    timer = Mock(return_value={"success": True, "minutes": 5, "label": "Timer"})
    monkeypatch.setattr(computer, "set_timer", timer)
    generate = Mock(spec=lambda prompt: None, side_effect=[
        "<tool_call><function=set_timer><parameter=minutes>1</parameter></tool_call>",
        "<tool_call><function=set_timer><parameter=minutes>5</parameter></tool_call>",
        LOOKUP_REFERENCE,
    ])

    result = loop.run_planned("Set a 5 minute timer", inference_fn=generate, llm_planning=False)

    assert result["status"] == "complete", result["final_response"]
    assert result["verified_facts"]["timer_minutes"] == 5
    timer.assert_called_once()
    assert generate.call_count == 2

"""Tests for FridayRuntimeService (Phase 2 runtime wiring)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from friday_bridge.omni_adapter import FakeOmniAdapter, SessionConfig
from friday_harness.runtime.events import EventPriority
from friday_harness.runtime.policy import ToolProposal
from friday_harness.runtime.service import FridayRuntimeService


def _service(tmp_path: Path, adapter: FakeOmniAdapter | None = None, **kwargs):
    return FridayRuntimeService(
        adapter=adapter or FakeOmniAdapter(responses=["Hello from runtime."], token_delay_sec=0.001),
        memory_db_path=tmp_path / "runtime_memory.db",
        **kwargs,
    )


def test_service_start_capabilities_persistent_pump_and_shutdown(tmp_path):
    pump_ran = []
    svc = _service(
        tmp_path,
        adapter=FakeOmniAdapter(responses=["ok"], emit_audio_24k=False, token_delay_sec=0.001),
    )
    try:
        svc.start()
        assert svc.started
        assert svc.session is not None and not svc.session.closed
        assert svc.capabilities is not None
        assert svc.capabilities.backend_name == "fake-omni"
        # Fake backend lacks verified 24k speech output; negotiation degrades honestly.
        assert "speech_out_24k" in svc.degraded_capabilities
        assert svc.session.config.enable_speech_out is False
        assert svc._pump_task is not None and not svc._pump_task.done()

        async def _enqueue_job():
            async def _job():
                pump_ran.append(True)
                return "ok"

            svc.runtime.scheduler.enqueue(
                EventPriority.BACKGROUND_TASK, _job, job_id="bg-test-job"
            )

        svc.call_soon(_enqueue_job)
        deadline = time.time() + 2.0
        while not pump_ran and time.time() < deadline:
            time.sleep(0.01)
        assert pump_ran == [True]
        assert svc._pump_task is not None and not svc._pump_task.done()
    finally:
        svc.shutdown()
    assert not svc.started
    assert svc.session is None


def test_service_fake_text_turn_streams_and_records_state(tmp_path):
    tokens = []
    answers = []
    states = []
    events = []
    adapter = FakeOmniAdapter(responses=["Hello world"], token_delay_sec=0.001)
    svc = _service(
        tmp_path,
        adapter=adapter,
        on_token=tokens.append,
        on_answer_complete=answers.append,
        on_state=states.append,
        on_event=events.append,
    )
    try:
        result = asyncio.run(svc.submit_text("Hi there", task_id="task-abc"))
        assert result["status"] == "completed"
        assert result["task_id"] == "task-abc"
        assert result["text"] == "Hello world"
        assert "".join(tokens) == "Hello world"
        assert answers and answers[-1]["status"] == "completed"
        task = svc.runtime.state.get_task("task-abc")
        assert task is not None and task.status.value == "completed"
        assert svc.runtime.state.ui_mode == "docked"
        assert any(e.get("kind") == "user.message" for e in events)
        assert adapter.recorded_turns[0]["text"] == "Hi there"
        assert states and states[-1]["tasks"][0]["status"] == "completed"
    finally:
        svc.shutdown()


def test_service_negotiates_unsupported_capabilities_honestly(tmp_path):
    adapter = FakeOmniAdapter(responses=["ok"], emit_audio_24k=False, loop_depths_supported=(1,))
    adapter._incremental_audio_prefill = False
    svc = _service(tmp_path, adapter=adapter)
    try:
        config = SessionConfig(
            mode="delegated",
            enable_audio_in=True,
            enable_speech_out=True,
            loop_depth=3,
            max_context_tokens=999_999,
        )
        svc.open_session(config)
        assert svc.session is not None
        negotiated = svc.session.config
        assert negotiated.loop_depth == 1
        assert negotiated.max_context_tokens <= svc.capabilities.max_context_tokens
        assert negotiated.enable_speech_out is False
        assert "speech_out_24k" in svc.degraded_capabilities
        assert "loop_depth_1" in svc.degraded_capabilities
        degraded_events = [
            e for e in [svc.runtime.state.degraded_components] if "speech_out_24k" in e
        ]
        assert degraded_events
    finally:
        svc.shutdown()


def test_service_approval_round_trip_emits_events_and_issues_bound_grant(tmp_path):
    approvals = []
    agent_events = []
    svc = _service(
        tmp_path,
        on_agent_event=agent_events.append,
    )

    def _on_approval(payload):
        approvals.append(payload)
        asyncio.run_coroutine_threadsafe(
            svc.resolve_approval(payload["approval_id"], True), svc.loop
        )

    svc.set_callback("approval", _on_approval)
    try:
        svc.start()
        proposal = ToolProposal(
            task_id="task-approval",
            tool="send_email",
            args={"to": "alice@example.com", "password": "hunter2"},
            expected_effect="Send an email",
            state_version=svc.runtime.state.version,
            idempotency_key="approval-test-1",
        )
        outcome = asyncio.run(svc.request_approval(proposal, reason="Send?", ttl_sec=2.0))
        assert outcome.approved is True
        assert outcome.grant_id
        assert outcome.proposal is not None
        assert outcome.proposal.state_version == svc.runtime.state.version
        assert approvals and approvals[0]["approval_id"] != outcome.grant_id
        assert approvals[0]["tool"] == "send_email"
        assert "hunter2" not in str(approvals[0]["args"])
        assert approvals[0]["args"]["password"] == "[REDACTED]"
        assert svc.runtime.state.pending_approval is None
        assert any(e.get("event_type") == "approval_requested" for e in agent_events)
        assert any(e.get("event_type") == "approval_resolved" for e in agent_events)
        grant = svc.policy_broker._grants.get(outcome.grant_id)
        assert grant is not None and grant.granted_by == "user"
    finally:
        svc.shutdown()


def test_service_stop_cancels_active_turn_under_100ms(tmp_path):
    first_token = []
    adapter = FakeOmniAdapter(
        responses=["one two three four five six seven eight nine ten"],
        token_delay_sec=0.05,
    )
    svc = _service(tmp_path, adapter=adapter, on_token=first_token.append)
    try:
        svc.start()

        async def _scenario():
            turn = asyncio.create_task(svc.submit_text("run slowly", task_id="task-stop"))
            while not first_token:
                await asyncio.sleep(0.005)
            started = time.monotonic()
            state = await svc.stop("user.stop")
            elapsed_ms = (time.monotonic() - started) * 1000.0
            result = await turn
            return state, elapsed_ms, result

        state, elapsed_ms, result = asyncio.run(_scenario())
        assert elapsed_ms < 100.0
        assert state.emergency_stopped is True
        assert result["status"] == "cancelled"
        task = svc.runtime.state.get_task("task-stop")
        assert task is not None and task.status.value == "cancelled"
    finally:
        svc.shutdown()


def test_service_recovers_inflight_tasks_as_paused_with_grant_renewal(tmp_path):
    svc1 = _service(tmp_path)
    try:
        svc1.start()
        asyncio.run(svc1.runtime.create_task("recover-1", "Finish report"))
        asyncio.run(
            svc1.runtime.emit(
                "task.transitioned",
                {"task_id": "recover-1", "status": "running"},
                source="runtime",
            )
        )
    finally:
        svc1.shutdown()

    recovered = []
    svc2 = _service(tmp_path, on_recovered_tasks=recovered.append)
    try:
        svc2.start()
        assert [t.id for t in svc2.recovered_tasks] == ["recover-1"]
        task = svc2.runtime.state.get_task("recover-1")
        assert task is not None
        assert task.status.value == "paused"
        assert task.needs_grant_renewal is True
        assert recovered and recovered[0][0]["task_id"] == "recover-1"
        assert recovered[0][0]["status"] == "paused"
        assert recovered[0][0]["needs_grant_renewal"] is True
    finally:
        svc2.shutdown()

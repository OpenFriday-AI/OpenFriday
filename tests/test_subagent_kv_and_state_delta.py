"""
Tests for Guide 03 Sections 2.1, 2.4, and 2.5 in SubAgentRunner:
- Byte-identical KV-cache prefix stabilization across turns (system + Turn 1 user)
  even when env.active_window mutates between turns.
- Dynamic Top-K tool pruning with deterministic alphabetical <tools> rendering,
  zero-emoji concise examples, and full runtime allowed_set enforcement.
- Actionable state-delta tool responses (_format_state_delta) for read/open-before-write
  patterns, read-only negative checks, zero-emoji & secret redaction, and execute_step wiring.
"""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence
from unittest.mock import patch

from friday_harness import (
    ActionParser,
    AuditReport,
    DeterministicAuditor,
    EnvironmentSnapshot,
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
    def __init__(self, responses: List[str], on_call=None):
        self.responses = list(responses)
        self.calls: List[str] = []
        self.on_call = on_call

    def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        call_idx = len(self.calls)
        self.calls.append(prompt)
        if self.on_call is not None:
            self.on_call(call_idx, prompt)
        text = self.responses.pop(0) if self.responses else "Done."
        return {"text": text}


class TestSubAgentKVCacheStability(unittest.TestCase):
    def setUp(self):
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
        self.runner = SubAgentRunner(
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.builder,
            policy=self.policy,
            registry=self.registry,
            workspace_root=self.root,
            top_k_tools=6,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_system_and_turn1_user_byte_identical_across_3_turns_with_changing_active_window(self):
        spec = self.registry.get("media")
        step = PlanStep(
            id="step_1",
            index=0,
            title="Play Speak Now on Spotify",
            description="Open Spotify and play 'Speak Now' and verify playback",
            subagent_role="media",
            subagent_name="MediaOps",
            domain="media",
            allowed_tools=list(spec.allowed_tools) + ["handoff_to_gui"],
            verification_hint="Verify Spotify audio is playing.",
        )
        bb = SharedBlackboard(objective=step.description, workspace_root=str(self.root))

        # Turn 1: ActiveWindow = "Desktop"
        env_t1 = EnvironmentSnapshot(work_dir=str(self.root), active_window="Desktop")
        p1 = self.runner._build_step_prompt(
            step=step,
            spec=spec,
            blackboard=bb,
            env=env_t1,
            step_dialogue=[],
            observation=None,
            prefill_thought=False,
        )

        # Turn 2: ActiveWindow = "Firefox"
        env_t2 = EnvironmentSnapshot(work_dir=str(self.root), active_window="Firefox")
        asst_t1 = "<tool_call><function=open_spotify><parameter=query>Speak Now</parameter></function></tool_call>"
        obs_t2 = "<tool_response>\nOpened Spotify search.\n<audit_status>VERIFIED: ok</audit_status>\n</tool_response>"
        p2 = self.runner._build_step_prompt(
            step=step,
            spec=spec,
            blackboard=bb,
            env=env_t2,
            step_dialogue=[{"role": "assistant", "content": asst_t1}],
            observation=obs_t2,
            prefill_thought=False,
        )

        # Turn 3: ActiveWindow = "Spotify"
        env_t3 = EnvironmentSnapshot(work_dir=str(self.root), active_window="Spotify")
        tool_t2_baked = (
            "<tool_response>\nOpened Spotify search.\n"
            "<audit_status>VERIFIED: ok</audit_status>\nActive Window: Firefox\n</tool_response>"
        )
        asst_t2 = "<tool_call><function=verify_audio_playback><parameter=query>Speak Now</parameter></function></tool_call>"
        obs_t3 = "<tool_response>\nAudio playing.\n<audit_status>VERIFIED: playing</audit_status>\n</tool_response>"
        p3 = self.runner._build_step_prompt(
            step=step,
            spec=spec,
            blackboard=bb,
            env=env_t3,
            step_dialogue=[
                {"role": "assistant", "content": asst_t1},
                {"role": "tool", "content": tool_t2_baked},
                {"role": "assistant", "content": asst_t2},
            ],
            observation=obs_t3,
            prefill_thought=False,
        )

        sys1 = _extract_block(p1, "system")
        sys2 = _extract_block(p2, "system")
        sys3 = _extract_block(p3, "system")

        # 1. System prompt MUST NOT contain volatile ActiveWindow
        self.assertNotIn("ActiveWindow", sys1)
        self.assertNotIn("Active Window:", sys1)
        self.assertNotIn("ActiveWindow", sys2)
        self.assertNotIn("ActiveWindow", sys3)

        # 2. Byte-for-byte equality of <|im_start|>system...<|im_end|> across Turn 1, 2, 3
        self.assertEqual(sys1.encode("utf-8"), sys2.encode("utf-8"))
        self.assertEqual(sys2.encode("utf-8"), sys3.encode("utf-8"))

        # 3. Byte-for-byte equality of Turn 1 <|im_start|>user...<|im_end|> across Turn 1, 2, 3
        usr1 = _extract_block(p1, "user", 0)
        usr2 = _extract_block(p2, "user", 0)
        usr3 = _extract_block(p3, "user", 0)
        self.assertEqual(usr1.encode("utf-8"), usr2.encode("utf-8"))
        self.assertEqual(usr2.encode("utf-8"), usr3.encode("utf-8"))
        self.assertIn("Active Window: Desktop<|im_end|>", usr1)
        self.assertNotIn("Firefox", usr2)
        self.assertNotIn("Spotify<|im_end|>", usr3)

        # 4. Live Active Window appears at the tail inside the newly appended <|im_start|>tool block
        tool_p2 = _extract_block(p2, "tool", 0)
        self.assertIn("Active Window: Firefox", tool_p2)

        tool0_p3 = _extract_block(p3, "tool", 0)
        tool1_p3 = _extract_block(p3, "tool", 1)
        self.assertIn("Active Window: Firefox", tool0_p3)
        self.assertIn("Active Window: Spotify", tool1_p3)

        # 5. Full prefix up to end of Turn 1 user is byte-identical across all 3 turns
        prefix1 = f"{sys1}\n{usr1}"
        self.assertTrue(p1.startswith(prefix1))
        self.assertTrue(p2.startswith(prefix1))
        self.assertTrue(p3.startswith(prefix1))

    def test_execute_step_preserves_byte_identical_prefix_when_env_active_window_changes(self):
        spec = self.registry.get("documents")
        csv_path = self.root / "budget.csv"
        csv_path.write_text("Item,Cost\nDesk,100\n", encoding="utf-8")
        step = PlanStep(
            id="step_kv",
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
            # Simulate active desktop window changing after Turn 1 and Turn 2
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
                "Updated budget.csv with Chair and Cost sum.",
            ],
            on_call=_mutate_window,
        )

        res = self.runner.execute_step(
            step,
            task_id="task-kv-e2e",
            blackboard=bb,
            inference_fn=inf,
            env_snapshot=env,
        )
        self.assertEqual(res.status, "done", res.summary)
        self.assertEqual(len(inf.calls), 3)

        p1, p2, p3 = inf.calls[0], inf.calls[1], inf.calls[2]
        self.assertEqual(_extract_block(p1, "system"), _extract_block(p2, "system"))
        self.assertEqual(_extract_block(p2, "system"), _extract_block(p3, "system"))
        self.assertEqual(_extract_block(p1, "user", 0), _extract_block(p2, "user", 0))
        self.assertEqual(_extract_block(p2, "user", 0), _extract_block(p3, "user", 0))

        # Turn 2 tool response carries live Active Window: Firefox AND state-delta Next: hint
        t2_tool = _extract_block(p2, "tool", 0)
        self.assertIn("Active Window: Firefox", t2_tool)
        self.assertIn("Next: File read only; call update_spreadsheet(...) to apply the requested changes.", t2_tool)
        self.assertNotIn("If the Step Instruction is now satisfied", t2_tool)

        # Turn 3 tool response carries live Active Window: Spotify
        t3_tool_latest = _extract_block(p3, "tool", 1)
        self.assertIn("Active Window: Spotify", t3_tool_latest)


class TestTopKToolPruningAndScopeDecoupling(unittest.TestCase):
    def setUp(self):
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
        self.registry = SubAgentRegistry(consolidated_roles=True)
        self.builder = HermesPromptBuilder()

    def tearDown(self):
        self.tmp.cleanup()

    def test_top_k_pruning_alphabetical_examples_and_full_runtime_allowed_set(self):
        ws_spec = self.registry.get("workspace")
        self.assertGreater(len(ws_spec.allowed_tools), 12)
        all_tools = list(ws_spec.allowed_tools) + ["handoff_to_gui"]

        runner = SubAgentRunner(
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.builder,
            policy=self.policy,
            registry=self.registry,
            workspace_root=self.root,
            top_k_tools=6,
        )
        target_dir = self.root / "pruned_ok_dir"
        step = PlanStep(
            id="step_topk",
            index=0,
            title="Append budget row",
            description="Append a new row to /tmp/budget.csv and sum Cost column",
            subagent_role="workspace",
            subagent_name="WorkspaceAgent",
            domain="spreadsheet",
            allowed_tools=all_tools,
        )
        bb = SharedBlackboard(objective=step.description, workspace_root=str(self.root))
        env = EnvironmentSnapshot(work_dir=str(self.root))

        prompt = runner._build_step_prompt(
            step=step,
            spec=ws_spec,
            blackboard=bb,
            env=env,
            step_dialogue=[],
            observation=None,
            prefill_thought=False,
        )
        tools_body = prompt.split("<tools>\n", 1)[1].split("\n</tools>", 1)[0]
        tool_objs = [json.loads(line) for line in tools_body.splitlines() if line.strip()]
        rendered_names = [t["name"] for t in tool_objs]

        # <= 7 tools (top_k=6 + handoff_to_gui) and strictly alphabetical
        self.assertLessEqual(len(rendered_names), 7)
        self.assertEqual(rendered_names, sorted(rendered_names))
        self.assertIn("handoff_to_gui", rendered_names)

        # Every rendered tool has a concise, zero-emoji example
        for obj in tool_objs:
            ex = obj.get("example", "")
            self.assertTrue(isinstance(ex, str) and ex.strip(), f"Missing example for {obj['name']}")
            self.assertEqual(ActionParser.strip_emojis(ex), ex)

        # Pick a valid tool in step.allowed_tools that is NOT in rendered_names (e.g. create_folder)
        # and verify runtime allowed_set STILL permits it without scope violation!
        self.assertIn("create_folder", all_tools)
        # Force a fake ToolRetriever that omits create_folder from top-K to prove runtime decoupling
        fake_mod = types.ModuleType("friday_harness.tool_retriever")
        captured_kwargs: Dict[str, Any] = {}

        class _FakeToolRetriever:
            def select_tools(
                self,
                query: str,
                candidate_tools: Sequence[str],
                *,
                top_k: int = 6,
                always_include: Sequence[str] = (),
            ) -> List[str]:
                captured_kwargs["query"] = query
                captured_kwargs["top_k"] = top_k
                captured_kwargs["always_include"] = tuple(always_include)
                picked = [
                    "update_spreadsheet",
                    "read_spreadsheet",
                    "create_spreadsheet",
                    "read_file",
                    "list_files",
                    "find_files",
                ]
                for inc in always_include:
                    if inc not in picked:
                        picked.append(inc)
                return picked

        fake_mod.ToolRetriever = _FakeToolRetriever  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"friday_harness.tool_retriever": fake_mod}):
            inf = _ScriptedInference([
                f"<tool_call><function=create_folder><parameter=path>{target_dir}</parameter></function></tool_call>",
                "Created folder.",
            ])
            res = runner.execute_step(
                step,
                task_id="task-topk-runtime",
                blackboard=bb,
                inference_fn=inf,
                env_snapshot=env,
            )

        self.assertEqual(res.status, "done", res.summary)
        self.assertTrue(target_dir.is_dir())
        self.assertEqual(captured_kwargs["top_k"], 6)
        self.assertEqual(captured_kwargs["always_include"], ("handoff_to_gui",))

        # Prompt passed to model must have rendered the 7 tools alphabetically and NOT create_folder
        t1_tools_body = inf.calls[0].split("<tools>\n", 1)[1].split("\n</tools>", 1)[0]
        t1_names = [json.loads(line)["name"] for line in t1_tools_body.splitlines() if line.strip()]
        self.assertEqual(t1_names, sorted(t1_names))
        self.assertEqual(len(t1_names), 7)
        self.assertNotIn("create_folder", t1_names)

        # top_k_tools=None injects ALL step.allowed_tools in alphabetical order
        runner_all = SubAgentRunner(
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.builder,
            policy=self.policy,
            registry=self.registry,
            workspace_root=self.root,
            top_k_tools=None,
        )
        p_all = runner_all._build_step_prompt(
            step=step,
            spec=ws_spec,
            blackboard=bb,
            env=env,
            step_dialogue=[],
            observation=None,
            prefill_thought=False,
        )
        all_body = p_all.split("<tools>\n", 1)[1].split("\n</tools>", 1)[0]
        all_rendered = [json.loads(line)["name"] for line in all_body.splitlines() if line.strip()]
        self.assertEqual(all_rendered, sorted(set(all_tools)))


class TestFormatStateDelta(unittest.TestCase):
    def test_all_four_read_open_before_write_patterns(self):
        ok_audit = AuditReport(passed=True, reason="Verified")

        # 1a. open_spotify with url_opened_only=True
        h_spotify = SubAgentRunner._format_state_delta(
            "open_spotify",
            {"success": True, "url_opened_only": True, "query": "Speak Now"},
            ok_audit,
            "Play Speak Now on Spotify",
        )
        self.assertTrue(h_spotify.startswith("Next: Audio is not playing yet."))
        self.assertIn("handoff_to_gui(", h_spotify)
        self.assertIn("Spotify", h_spotify)
        self.assertIn("click Play", h_spotify)
        self.assertEqual(ActionParser.strip_emojis(h_spotify), h_spotify)

        # 1b. open_youtube with playing=False
        h_yt = SubAgentRunner._format_state_delta(
            "open_youtube",
            {"success": True, "playing": False, "query": "lofi beats"},
            ok_audit,
            "Play lofi beats on YouTube",
        )
        self.assertTrue(h_yt.startswith("Next: Audio is not playing yet."))
        self.assertIn("handoff_to_gui(", h_yt)
        self.assertIn("YouTube", h_yt)
        self.assertEqual(ActionParser.strip_emojis(h_yt), h_yt)

        # 2. read_spreadsheet on append/update/sum step
        h_csv = SubAgentRunner._format_state_delta(
            "read_spreadsheet",
            {"success": True, "rows": [["Desk", 100]]},
            ok_audit,
            "Append row Chair, Office, 250 to /tmp/budget.csv and sum Cost",
        )
        self.assertEqual(
            h_csv,
            "Next: File read only; call update_spreadsheet(...) to apply the requested changes.",
        )

        # 3. open_slack / open_discord / open_teams / open_whatsapp on draft/save/send step
        for chat_tool in ("open_slack", "open_discord", "open_teams", "open_whatsapp"):
            h_chat = SubAgentRunner._format_state_delta(
                chat_tool,
                {"success": True, "opened": True},
                ok_audit,
                "Draft a Slack message in #eng saying 'Standup in 5 min'",
            )
            self.assertEqual(
                h_chat,
                "Next: Channel opened only; call send_chat_message(..., draft_only=true) to save the draft.",
                msg=f"Unexpected hint for {chat_tool}",
            )

        # 4. check_email on draft/reply/compose step
        h_mail = SubAgentRunner._format_state_delta(
            "check_email",
            {"success": True, "messages": [{"from": "sarah@example.com"}]},
            ok_audit,
            "Check unread emails and draft a reply to sarah@example.com",
        )
        self.assertEqual(
            h_mail,
            "Next: Inbox checked; call draft_email(...) with the exact requested recipient, subject, and body.",
        )

    def test_no_spurious_hint_for_readonly_or_already_playing_or_failed_tools(self):
        ok_audit = AuditReport(passed=True, reason="Verified")

        self.assertEqual(
            SubAgentRunner._format_state_delta(
                "check_email",
                {"success": True, "unread": 2},
                ok_audit,
                "Check unread emails in Inbox",
            ),
            "",
        )
        self.assertEqual(
            SubAgentRunner._format_state_delta(
                "read_spreadsheet",
                {"success": True, "rows": []},
                ok_audit,
                "Read /tmp/budget.csv and report the items",
            ),
            "",
        )
        self.assertEqual(
            SubAgentRunner._format_state_delta(
                "open_slack",
                {"success": True},
                ok_audit,
                "Open Slack",
            ),
            "",
        )
        self.assertEqual(
            SubAgentRunner._format_state_delta(
                "open_spotify",
                {"success": True, "playing": True, "url_opened_only": False},
                ok_audit,
                "Play Speak Now on Spotify",
            ),
            "",
        )
        self.assertEqual(
            SubAgentRunner._format_state_delta(
                "read_spreadsheet",
                {"success": False, "error": "File not found"},
                AuditReport(passed=False, reason="Missing file"),
                "Append row to /tmp/missing.csv and sum Cost",
            ),
            "",
        )

    def test_state_delta_strips_emojis_and_redacts_secrets(self):
        h = SubAgentRunner._format_state_delta(
            "open_spotify",
            {
                "success": True,
                "url_opened_only": True,
                "target_window": "Spotify 🎵",
                "query": "Speak Now sk-secret1234567890abcdef Bearer tok_9999999999 🚀",
            },
            None,
            "Play Speak Now 🎶",
        )
        self.assertTrue(h.startswith("Next:"))
        self.assertEqual(ActionParser.strip_emojis(h), h)
        self.assertNotIn("🎵", h)
        self.assertNotIn("🚀", h)
        self.assertNotIn("sk-secret1234567890abcdef", h)
        self.assertNotIn("tok_9999999999", h)
        self.assertIn("[REDACTED]", h)


if __name__ == "__main__":
    unittest.main()

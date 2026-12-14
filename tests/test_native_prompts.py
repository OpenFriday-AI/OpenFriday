from friday_harness.grammars import build_xml_tool_grammar
from friday_harness.prompt import FRIDAY_CORE, get_compact_system_prompt
from friday_harness.prompt_builder import HermesPromptBuilder
from friday_harness.role_prompts import assistant_history, assistant_prefix


def test_native_generation_contract():
    assert assistant_prefix(True).rstrip().endswith("assistant\n<think>")
    assert assistant_prefix(False).endswith("assistant\n<think></think>")
    assert get_compact_system_prompt().startswith(FRIDAY_CORE)
    assert "<thought>" not in get_compact_system_prompt()
    assert "check_email(" not in get_compact_system_prompt()
    grammar = build_xml_tool_grammar(["read_file"])
    assert "</think>" in grammar and "thought>" not in grammar
    builder = HermesPromptBuilder()
    for fmt in ("xml", "python"):
        messages = builder.build_visual_gui_messages(
            "Save", 800, 600, tool_format=fmt,
            history=[{"assistant_text":"<thought>check</thought>done"}],
        )
        assert "<thought>" not in str(messages)
    scoped = builder.build_stable_tier(allowed_tools=["git_status"])
    assert "<function=git_status>" in scoped
    assert "<function=read_file>" not in scoped


def test_old_history_is_normalized_only_at_the_boundary():
    for old in (
        "<thought>x</thought>ok",
        "<THOUGHT>x</THOUGHT>ok",
        "<think></think><thought>x</thought>ok",
        "<think></think>\n<THOUGHT>x</THOUGHT>ok",
    ):
        assert assistant_history(old) == "<think>x</think>ok"
    assert assistant_history("x</thought>ok") == "<think>\nx</think>ok"
    assert assistant_history("1 < 2\n</think>\nok") == "<think>\n1 < 2\n</think>\nok"
    assert assistant_history("<think>x") == "<think>x\n</think>"
    literal = "Show <thought>example</thought>."
    assert assistant_history(literal) == "<think></think>" + literal
    assert assistant_history("<think></think>" + literal) == "<think></think>" + literal


def test_visual_history_and_interactive_none_mode_normalize_tags():
    from interactive import InteractiveSession

    builder = HermesPromptBuilder()
    messages = builder.build_visual_gui_messages(
        "Save",
        800,
        600,
        tool_format="python",
        history=[
            {"assistant_text": "check\n</thought>\n```python\nagent.done()\n```"},
            {"assistant_text": "<think></think>\n<THOUGHT>again</THOUGHT>done"},
        ],
    )
    assert "thought>" not in str(messages).lower()

    session = InteractiveSession(system_prompt="You are Friday.", reasoning_mode="none")
    session.history.append({"role": "user", "content": "hi"})
    session.history.append({"role": "assistant", "content": "Hello."})
    prompt, prefix = session.build_chatml_prompt("next")
    assert prefix == ""
    assert "<|im_start|>assistant\n<think></think>Hello.<|im_end|>" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")


def test_prefill_thought_without_env_flag_preserves_truncated_think(monkeypatch):
    from friday_harness.action_parser import ActionParser
    from friday_harness.agent_loop import FridayAgentLoop
    from friday_harness.auditor import DeterministicAuditor
    from friday_harness.computer import FridayComputer
    from friday_harness.metrics import RunMetricsCollector
    from friday_harness.planner import PlanStep
    from friday_harness.safety import SafetyPolicy
    from friday_harness.subagents import SharedBlackboard, SubAgentRunner

    monkeypatch.delenv("FRIDAY_THINKING", raising=False)
    prompts = []

    class TruncatedThinkInference:
        def generate(self, prompt, **kwargs):
            prompts.append(prompt)
            if len(prompts) == 1:
                return {"text": "Still checking files before acting"}
            return {"text": "Done.\n</think>\nI checked the folder."}

    collector = RunMetricsCollector()
    loop = FridayAgentLoop(
        computer=FridayComputer(headless=True),
        inference=TruncatedThinkInference(),
        auditor=DeterministicAuditor(),
        max_steps=2,
    )
    loop.run("Check my files", prefill_thought=True, metrics_collector=collector)
    assert prompts[0].endswith("<|im_start|>assistant\n<think>\n")
    assert collector.tokens["reasoning"] > 0

    sub_prompts = []

    def sub_infer(prompt, **kwargs):
        sub_prompts.append(prompt)
        if len(sub_prompts) == 1:
            return {"text": "Still checking files before acting"}
        return {"text": "Done.\n</think>\nChecked."}

    sub_collector = RunMetricsCollector()
    comp = FridayComputer(headless=True)
    runner = SubAgentRunner(
        computer=comp,
        parser=ActionParser(comp),
        auditor=DeterministicAuditor(),
        prompt_builder=HermesPromptBuilder(),
        policy=SafetyPolicy(),
    )
    step = PlanStep(
        id="s1",
        index=0,
        title="Check files",
        description="List files in /tmp",
        subagent_role="files",
        subagent_name="FileHelper",
        domain="files",
        allowed_tools=["list_files"],
    )
    runner.execute_step(
        step,
        task_id="t1",
        blackboard=SharedBlackboard(objective="Check files"),
        inference_fn=sub_infer,
        prefill_thought=True,
        metrics_collector=sub_collector,
    )
    assert sub_prompts[0].endswith("<|im_start|>assistant\n<think>\n")
    assert sub_collector.tokens["reasoning"] > 0
    assert "<|im_start|>assistant\n<think>\nStill checking files before acting\n</think><|im_end|>" in sub_prompts[1]


def test_visual_handoff_tracks_runtime_capability_and_never_recurses():
    from types import SimpleNamespace
    from friday_harness.subagents import SubAgentRegistry, SubAgentRunner

    registry = SubAgentRegistry()
    media, gui = registry.get("media"), registry.get("gui")
    step = SimpleNamespace(allowed_tools=["open_spotify", "handoff_to_gui"], execution_mode="tool")
    runner = SimpleNamespace(visual_handoff_available=False)
    assert SubAgentRunner._step_tools(runner, step, media) == ["open_spotify"]
    runner.visual_handoff_available = True
    assert "handoff_to_gui" not in SubAgentRunner._step_tools(runner, step, gui)
    step.allowed_tools = ["open_spotify"]
    assert SubAgentRunner._step_tools(runner, step, media) == ["open_spotify", "handoff_to_gui"]
    assert step.allowed_tools == ["open_spotify"]


def test_no_unavailable_gui_hint_after_partial_media_result():
    from friday_harness.subagents import SubAgentRunner

    hint = SubAgentRunner._format_state_delta(
        "open_spotify", {"url_opened_only":True}, None, "Play music", can_handoff=False
    )
    assert "handoff_to_gui" not in hint
    assert "unconfirmed" in hint

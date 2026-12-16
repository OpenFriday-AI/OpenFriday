"""
Unit tests for Milestone 1:
- Typed, secret-redacted AgentEvent bus (friday_harness/events.py)
- Multi-domain detection, daily tool completeness & allowed_tools scoping (prompt_builder.py)
- Action schema sync (prompt.py)
- Fast pruned find_files (computer.py)
- workspace_root-aware relative paths & English zero-emoji summaries (action_parser.py)
- Configurable max_new_tokens, screenshot aliases & <think>/<thought> stripping (agent_loop.py)
- Thread-safe inference lock, image marker alignment & CLI --image forwarding (llamacpp_engine.py)
"""

import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import friday_harness
from friday_harness import (
    ActionParser,
    ActionResult,
    AgentEvent,
    AgentEventEmitter,
    AgentEventType,
    AgentPhase,
    FridayAgentLoop,
    FridayComputer,
    HermesPromptBuilder,
    TaskContract,
    attach_overlay_metadata,
    build_overlay_metadata,
    get_action_schema,
)
from lfm3_inference_engines.engines import llamacpp_engine
from lfm3_inference_engines.engines.llamacpp_engine import LlamaCppInferenceEngine


class _RecordingInference:
    """Minimal mock inference engine capturing prompts and max_new_tokens."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt, max_new_tokens=128, temperature=0.1, **kwargs):
        self.calls.append({
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "image_base64": kwargs.get("image_base64"),
            "screen_metadata": kwargs.get("screen_metadata"),
        })
        if self.responses:
            return {"text": self.responses.pop(0)}
        return {"text": "Done."}


class TestAgentEventBus(unittest.TestCase):
    def test_exports_and_enum_serialization(self):
        for symbol in ("AgentPhase", "AgentEventType", "AgentEvent", "AgentEventEmitter"):
            self.assertIn(symbol, friday_harness.__all__)
            self.assertTrue(hasattr(friday_harness, symbol))

        self.assertEqual(
            {p.name for p in AgentPhase},
            {
                "IDLE", "PLANNING", "EXECUTING", "TOOL_RUNNING", "AUDITING",
                "AWAITING_APPROVAL", "COMPLETED", "FAILED", "BLOCKED", "CANCELLED",
            },
        )
        self.assertEqual(
            {t.name for t in AgentEventType},
            {
                "TASK_STARTED", "PHASE_CHANGED", "PLAN_CREATED", "PLAN_UPDATED",
                "SUBAGENT_STARTED", "SUBAGENT_FINISHED", "TOOL_STARTED", "TOOL_LOG",
                "TOOL_FINISHED", "AUDIT_RESULT", "APPROVAL_REQUESTED", "APPROVAL_RESOLVED",
                "TOKEN_DELTA", "CONTEXT_UPDATED", "CURSOR_MOVED", "TASK_FINISHED",
            },
        )

        ev = AgentEvent(
            event_type=AgentEventType.PHASE_CHANGED,
            task_id="task-42",
            phase=AgentPhase.EXECUTING,
            step_id="step-1",
            subagent_role="coder",
            subagent_name="CodeWorker",
            trace_id="trace-abc",
            payload={"nested_phase": AgentPhase.TOOL_RUNNING, "ok": True},
        )
        data = ev.to_dict()
        self.assertEqual(data["event_type"], "phase_changed")
        self.assertEqual(data["phase"], "executing")
        self.assertEqual(data["payload"]["nested_phase"], "tool_running")
        parsed = json.loads(ev.to_json())
        self.assertEqual(parsed["task_id"], "task-42")
        self.assertEqual(parsed["subagent_role"], "coder")

    def test_secret_redaction_and_base64_stripping(self):
        big_b64 = "A" * 70000
        ev = AgentEvent(
            event_type=AgentEventType.TOOL_FINISHED,
            task_id="task-sec",
            phase=AgentPhase.TOOL_RUNNING,
            payload={
                "api_key": "sk-supersecretkey1234567890",
                "password": "my-secret-password",
                "note": "Authorization: Bearer tok_abcdef123456 and https://alice:pass123@example.com/api",
                "nested": [{"token": "ghp_1234567890abcdefghij"}],
                "base64_image": big_b64,
                "raw_blob": big_b64,
            },
        )
        d = ev.to_dict()
        raw_json = ev.to_json()
        self.assertNotIn("sk-supersecretkey1234567890", raw_json)
        self.assertNotIn("my-secret-password", raw_json)
        self.assertNotIn("tok_abcdef123456", raw_json)
        self.assertNotIn("alice:pass123", raw_json)
        self.assertNotIn("ghp_1234567890abcdefghij", raw_json)
        self.assertTrue(d["payload"]["base64_image"].startswith("[STRIPPED_BASE64:"))
        self.assertTrue(d["payload"]["raw_blob"].startswith("[STRIPPED_BASE64:"))

        # Explicit screenshot_b64 in CONTEXT_UPDATED must be preserved intact even when > 64KB
        ctx_ev = AgentEvent(
            event_type=AgentEventType.CONTEXT_UPDATED,
            task_id="task-ctx",
            phase=AgentPhase.EXECUTING,
            payload={
                "screenshot_b64": big_b64,
                "other_b64": big_b64,
                "secret_note": "api_key=sk-secret999999999999",
            },
        )
        ctx_dict = ctx_ev.to_dict()
        self.assertEqual(ctx_dict["payload"]["screenshot_b64"], big_b64)
        self.assertTrue(ctx_dict["payload"]["other_b64"].startswith("[STRIPPED_BASE64:"))
        self.assertNotIn("sk-secret999999999999", ctx_dict["payload"]["secret_note"])

    def test_emitter_swallows_listener_exceptions(self):
        received = []

        def flaky_listener(_ev):
            raise RuntimeError("UI listener crashed")

        def healthy_listener(ev):
            received.append(ev)

        emitter = AgentEventEmitter(on_event=flaky_listener)
        emitter.add_listener(healthy_listener)
        emitted = emitter.emit_event(
            AgentEventType.TASK_STARTED,
            "task-1",
            phase=AgentPhase.PLANNING,
            payload={"goal": "Check schedule"},
        )
        self.assertEqual(len(received), 1)
        self.assertIs(received[0], emitted)

    def test_overlay_metadata_extraction_and_event_data_alias(self):
        # 1. Click with model coordinates
        click_meta = build_overlay_metadata(
            "computer.click",
            {"x": 512, "y": 288},
            subagent_name="GuiAgent",
            canvas_size=(1024, 576),
        )
        self.assertIsNotNone(click_meta)
        self.assertEqual(click_meta["subagent"], "GuiAgent")
        self.assertEqual(click_meta["action_name"], "click")
        self.assertEqual(click_meta["action_kind"], "click")
        self.assertEqual(click_meta["target_point"], {"x": 512, "y": 288})
        self.assertEqual(click_meta["coordinate_space"], "model")
        self.assertEqual(click_meta["canvas_size"], {"width": 1024, "height": 576})
        self.assertIn("GuiAgent", click_meta["label"])

        # 2. Bounding rect derives center target_point and preserves physical space
        rect_meta = build_overlay_metadata(
            "click_element",
            {"bbox": {"x": 100, "y": 200, "width": 80, "height": 40}, "is_model_coords": False},
            subagent_role="media",
        )
        self.assertIsNotNone(rect_meta)
        self.assertEqual(rect_meta["target_rect"], {"x": 100, "y": 200, "width": 80, "height": 40})
        self.assertEqual(rect_meta["target_point"], {"x": 140, "y": 220})
        self.assertEqual(rect_meta["coordinate_space"], "physical")
        self.assertEqual(rect_meta["subagent"], "media")

        # 3. Drag produces target_point + end_point without spurious target_rect
        drag_meta = build_overlay_metadata(
            "drag",
            {"x1": 100, "y1": 150, "x2": 400, "y2": 350},
            subagent_name="ComputerAgent",
        )
        self.assertIsNotNone(drag_meta)
        self.assertEqual(drag_meta["action_kind"], "drag")
        self.assertEqual(drag_meta["target_point"], {"x": 100, "y": 150})
        self.assertEqual(drag_meta["end_point"], {"x": 400, "y": 350})
        self.assertNotIn("target_rect", drag_meta)

        # 4. Normalized coordinates auto-detected
        norm_meta = build_overlay_metadata("move_mouse", {"x": 0.5, "y": 0.25})
        self.assertIsNotNone(norm_meta)
        self.assertEqual(norm_meta["coordinate_space"], "normalized")

        # 5. Sensitive typing masks text in label
        sec_meta = build_overlay_metadata(
            "type_text",
            {"text": "super-secret-pass", "sensitive": True},
            subagent_name="GuiAgent",
        )
        self.assertIsNotNone(sec_meta)
        self.assertNotIn("super-secret-pass", sec_meta["label"])

        # 6. Non-GUI tool without coordinates returns None
        self.assertIsNone(build_overlay_metadata("read_file", {"path": "README.md"}))

        # 7. attach_overlay_metadata + AgentEvent.data alias + to_dict()
        payload = {"tool": "click", "args": {"x": 512, "y": 288}}
        attach_overlay_metadata(payload, click_meta)
        ev = AgentEvent(
            event_type=AgentEventType.TOOL_STARTED,
            task_id="task-ovl",
            phase=AgentPhase.TOOL_RUNNING,
            subagent_name="GuiAgent",
            payload=payload,
        )
        self.assertIs(ev.data, ev.payload)
        self.assertEqual(ev.data["action_name"], "click")
        self.assertEqual(ev.data["target_point"], {"x": 512, "y": 288})
        self.assertEqual(ev.data["coordinate_space"], "model")
        self.assertEqual(ev.data["subagent"], "GuiAgent")
        serialized = ev.to_dict()
        self.assertEqual(serialized["payload"]["overlay"]["target_point"], {"x": 512, "y": 288})
        self.assertEqual(serialized["payload"]["coordinate_space"], "model")

    def test_overlay_metadata_som_scroll_hotkey_and_live_cursor(self):
        from friday_harness.grounding import UIElement
        from friday_harness.mouse import MouseController

        # 1. Pre-execution SoM element_id resolves bbox, center, and plain label
        elem = UIElement(
            id=7,
            role="button",
            name="Search",
            bbox_physical=(200, 100, 400, 160),
            bbox_model=(100, 50, 200, 80),
            source="atspi",
        )
        som_meta = build_overlay_metadata(
            "click_element",
            {"element_id": 7},
            active_elements={7: elem},
            canvas_size=(1024, 576),
        )
        self.assertIsNotNone(som_meta)
        self.assertEqual(som_meta["target_rect"], {"x": 100, "y": 50, "width": 100, "height": 30})
        self.assertEqual(som_meta["target_point"], {"x": 150, "y": 65})
        self.assertEqual(som_meta["element_name"], "Search")
        self.assertEqual(som_meta["plain_label"], 'Clicking "Search"')

        # 2. Scroll metadata extracts direction & plain label
        scroll_meta = build_overlay_metadata("scroll", {"clicks": -4})
        self.assertIsNotNone(scroll_meta)
        self.assertEqual(scroll_meta["action_kind"], "scroll")
        self.assertEqual(scroll_meta["direction"], "down")
        self.assertEqual(scroll_meta["plain_label"], "Scrolling down")

        # 3. Hotkey metadata extracts keycap tokens & plain label
        hk_meta = build_overlay_metadata("hotkey", {"keys": ["ctrl", "l"]})
        self.assertIsNotNone(hk_meta)
        self.assertEqual(hk_meta["action_kind"], "hotkey")
        self.assertEqual(hk_meta["keys"], ["Ctrl", "L"])
        self.assertEqual(hk_meta["plain_label"], "Pressing Ctrl + L")

        # 4. MouseController live cursor callback emits coordinates even without GUI backend
        recorded = []
        mouse = MouseController(display_controller=None, on_cursor_move=lambda x, y, st: recorded.append((x, y, st)))
        mouse._is_wayland = False
        mouse.move(320, 240, smooth=False, from_model_coords=False)
        self.assertTrue(any(pt[0] == 320 and pt[1] == 240 for pt in recorded))

    def test_visual_gui_loop_invokes_on_action_start_before_execute(self):
        order = []
        responses = [
            "```python\nagent.click(400, 250)\n```",
            "```python\nagent.done()\n```",
        ]

        def fake_capture():
            return ("", "Browser", 1024, 576)

        def fake_vlm(_msgs):
            return responses.pop(0) if responses else "```python\nagent.done()\n```"

        def fake_exec(act):
            order.append(("exec", act))
            return True, "clicked"

        def on_start(step, tool, act, args):
            order.append(("start", tool, args.get("x"), args.get("y")))

        comp = FridayComputer(headless=True)
        loop = FridayAgentLoop(computer=comp, inference=None, parser=ActionParser(comp))
        res = loop.run_visual_gui_task(
            instruction="Click Search button",
            max_steps=3,
            capture_fn=fake_capture,
            execute_fn=fake_exec,
            vlm_callable=fake_vlm,
            on_action_start=on_start,
            pre_action_delay_s=0.0,
            verify_fn=lambda: (True, "ok"),
        )
        self.assertEqual(res["status"], "complete")
        self.assertGreaterEqual(len(order), 2)
        self.assertEqual(order[0], ("start", "click", 400, 250))
        self.assertEqual(order[1][0], "exec")

    def test_subagent_gui_click_emits_structured_overlay_metadata(self):
        from friday_harness import (
            DeterministicAuditor,
            PlanStep,
            SafetyPolicy,
            SharedBlackboard,
            SubAgentRegistry,
            SubAgentRunner,
        )

        events = []
        emitter = AgentEventEmitter(on_event=events.append)
        with tempfile.TemporaryDirectory() as tmp:
            computer = FridayComputer(storage_root=tmp, headless=True)
            runner = SubAgentRunner(
                computer=computer,
                parser=ActionParser(computer=computer),
                auditor=DeterministicAuditor(),
                prompt_builder=HermesPromptBuilder(),
                policy=SafetyPolicy(),
            )
            registry = SubAgentRegistry()
            spec = registry.get("gui")
            step = PlanStep(
                id="step_gui_1",
                index=1,
                title="Click Search button",
                description="Click the search icon at (420, 180)",
                subagent_role=spec.role,
                subagent_name=spec.name,
                domain="gui",
                allowed_tools=["click"],
            )

            def _fake_inf(_prompt, **_kw):
                return '<tool_call>\n<function=click><parameter=x>420</parameter><parameter=y>180</parameter></function>\n</tool_call>'

            runner.execute_step(
                step,
                task_id="task-gui-overlay",
                blackboard=SharedBlackboard(objective="Click the search icon"),
                inference_fn=_fake_inf,
                emitter=emitter,
            )

        started = [e for e in events if e.event_type == AgentEventType.TOOL_STARTED]
        finished = [e for e in events if e.event_type == AgentEventType.TOOL_FINISHED]
        self.assertTrue(started)
        self.assertTrue(finished)
        for ev in (started[0], finished[0]):
            self.assertEqual(ev.data["action_name"], "click")
            self.assertEqual(ev.data["subagent"], spec.name)
            self.assertEqual(ev.data["target_point"], {"x": 420, "y": 180})
            self.assertEqual(ev.data["coordinate_space"], "model")
            self.assertEqual(ev.data["overlay"]["action_kind"], "click")
            self.assertIn("canvas_size", ev.data["overlay"])


class TestDomainsAndPromptBuilder(unittest.TestCase):
    def setUp(self):
        self.builder = HermesPromptBuilder()

    def test_domain_tool_completeness_and_shopping_query_param(self):
        cal_tier = self.builder.build_stable_tier(domain="calendar")
        for tool in ("complete_todo", "list_todos", "set_timer", "add_todo", "check_schedule", "add_meeting", "set_reminder"):
            self.assertIn(f"<function={tool}>", cal_tier)

        browser_tier = self.builder.build_stable_tier(domain="browser")
        for tool in ("lookup_tutorial", "read_news", "quick_answer", "check_documentation", "search", "open_url"):
            self.assertIn(f"<function={tool}>", browser_tier)

        msg_tier = self.builder.build_stable_tier(domain="messaging")
        for tool in ("open_teams", "open_whatsapp", "open_slack", "open_discord", "send_chat_message"):
            self.assertIn(f"<function={tool}>", msg_tier)

        media_tier = self.builder.build_stable_tier(domain="media")
        media_tools = (
            "play_ambient_sound",
            "play_local_media",
            "open_spotify",
            "open_youtube",
            "play_podcast",
            "verify_audio_playback",
        )
        for tool in media_tools:
            self.assertIn(f"<function={tool}>", media_tier)

        gui_tier = self.builder.build_stable_tier(domain="gui")
        gui_tools = (
            "open_app",
            "focus_window",
            "take_screenshot",
            "move",
            "click",
            "double_click",
            "right_click",
            "type_text",
            "press_key",
            "hotkey",
            "wait",
        )
        for tool in gui_tools:
            self.assertIn(f"<function={tool}>", gui_tier)

        shop_tier = self.builder.build_stable_tier(domain="shopping")
        self.assertIn("<function=compare_prices><parameter=query>", shop_tier)
        self.assertNotIn("<function=compare_prices><parameter=item>", shop_tier)

        # GUI-capable domains include GUI tools when coordinate_mode=True
        for dom in ("media", "browser", "calendar", "document", "presentation", "game"):
            coord_tier = self.builder.build_stable_tier(domain=dom, coordinate_mode=True)
            self.assertIn("<function=take_screenshot>", coord_tier)
            self.assertIn("<function=click>", coord_tier)

    def test_multi_domain_detection_and_merged_specs(self):
        goal = "Check my unread emails and schedule a meeting at 14:00, then play rain ambient sound"
        detected = TaskContract.detect_domains(goal)
        self.assertEqual(detected[0], "email")
        self.assertIn("calendar", detected)
        self.assertIn("media", detected)

        contract = TaskContract(objective=goal)
        self.assertEqual(contract.domain, "email")
        self.assertEqual(contract.domains, detected)

        merged = self.builder.build_stable_tier(domains=["email", "calendar", "media"])
        self.assertIn("<function=draft_email>", merged)
        self.assertIn("<function=add_meeting>", merged)
        self.assertIn("<function=play_ambient_sound>", merged)
        # Ensure no duplicate <function=...> specs inside the Available Tools section
        tools_section = merged.split("Available Tools", 1)[1]
        funcs = re.findall(r"<function=([a-zA-Z0-9_.\-]+)>", tools_section)
        self.assertEqual(len(funcs), len(set(funcs)))

    def test_allowed_tools_scoping_and_prefill_thought(self):
        scoped = self.builder.build_stable_tier(allowed_tools=["read_file", "git_status", "compare_prices"])
        tools_section = scoped.split("Available Tools (scoped):", 1)[1]
        self.assertIn("<function=read_file>", tools_section)
        self.assertIn("<function=git_status>", tools_section)
        self.assertIn("<function=compare_prices><parameter=query>", tools_section)
        self.assertNotIn("<function=bash>", tools_section)
        self.assertNotIn("<function=draft_email>", tools_section)

        contract = TaskContract(objective="Check git status")
        no_prefill = self.builder.build_chatml_messages(
            contract,
            prefill_thought=False,
            allowed_tools=["git_status"],
        )
        self.assertTrue(no_prefill.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("<function=git_status>", no_prefill)
        self.assertNotIn("<function=git_push>", no_prefill)

        with_prefill = self.builder.build_chatml_messages(contract, prefill_thought=True)
        self.assertTrue(with_prefill.endswith("<|im_start|>assistant\n<think>\n"))

    def test_action_schema_contains_all_missing_tools(self):
        schema = get_action_schema()
        names = [entry["name"] for entry in schema]
        self.assertEqual(len(names), len(set(names)))
        expected_added = {
            "add_todo",
            "find_documents",
            "find_files",
            "move_to_trash",
            "open_slack",
            "open_spotify",
            "open_url",
            "open_youtube",
            "read_spreadsheet",
            "search",
            "take_screenshot",
            "verify_audio_playback",
        }
        self.assertTrue(expected_added.issubset(set(names)))


class TestComputerParserAndAgentLoop(unittest.TestCase):
    def test_find_files_skips_heavy_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep_file = root / "src" / "main.py"
            keep_file.parent.mkdir(parents=True)
            keep_file.write_text("print('ok')\n")

            for skip_dir in (
                ".git", ".venv", "test_venv", "node_modules", "__pycache__",
                ".pytest_cache", ".mypy_cache", ".cache", "dist", "build",
            ):
                d = root / skip_dir
                d.mkdir(parents=True)
                (d / "ignored.py").write_text("ignored = True\n")

            computer = FridayComputer(storage_root=str(root), headless=True)
            res = computer.find_files(pattern="*.py", base_dir=str(root))
            self.assertTrue(res["success"])
            self.assertEqual(res["count"], 1)
            self.assertEqual(Path(res["latest"]).resolve(), keep_file.resolve())

    def test_pre_hook_workspace_root_and_english_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            ws.mkdir()
            computer = FridayComputer(storage_root=str(ws), headless=True)
            parser = ActionParser(computer, workspace_root=ws)

            _, args = parser._default_pre_hook("create_file", {"path": "notes/plan.md", "content": "hi"})
            self.assertEqual(Path(args["path"]).resolve(), (ws / "notes" / "plan.md").resolve())

            # Without storage_root/workspace_root, explicit relative subdirs are NOT forced into Desktop
            bare_computer = FridayComputer(headless=True)
            bare_parser = ActionParser(bare_computer)
            _, sub_args = bare_parser._default_pre_hook("create_file", {"path": "subdir/out.txt", "content": "hi"})
            self.assertEqual(sub_args["path"], "subdir/out.txt")

            # Clean English zero-emoji summarize_result
            self.assertEqual(
                ActionParser.summarize_result(ActionResult(success=True, actions_executed=[])),
                "Done.",
            )
            self.assertEqual(
                ActionParser.summarize_result(ActionResult(success=False, actions_executed=["bash"], error=None)),
                "Error: Error executing action",
            )
            self.assertEqual(
                ActionParser.summarize_result(ActionResult(success=True, actions_executed=["read_file"], output=None)),
                "Executed: read_file",
            )

    def test_think_and_thought_compatibility(self):
        self.assertEqual(ActionParser.extract_thought("<think>Plan step</think>Hello"), "Plan step")
        self.assertEqual(ActionParser.extract_thought("Prefilled reasoning</think>Answer"), "Prefilled reasoning")
        self.assertEqual(ActionParser.strip_code_blocks("<think>Internal</think>Visible answer"), "Visible answer")
        self.assertEqual(ActionParser.strip_code_blocks("<thought>Internal</thought>Visible answer"), "Visible answer")
        self.assertEqual(FridayAgentLoop.strip_reasoning_tags("<think>secret</think> Final text"), "Final text")
        self.assertEqual(FridayAgentLoop.strip_reasoning_tags("<thought>secret</thought> Final text"), "Final text")

    def test_agent_loop_max_tokens_and_screenshot_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            computer = FridayComputer(storage_root=tmp, headless=True)
            fake_shot = {
                "success": True,
                "action": "take_screenshot",
                "path": os.path.join(tmp, "shot.jpg"),
                "base64_image": "iVBORw0KGgoFakeShot",
                "metadata": {"scaled_width": 1024, "scaled_height": 576},
                "summary": "Captured screenshot (1024x576).",
            }
            inf = _RecordingInference([
                "<think>Capture screen first.</think>\n<tool_call><function=capture_screen></function></tool_call>",
                "<think>All done.</think>\nCaptured the screen cleanly.",
            ])
            loop = FridayAgentLoop(computer=computer, inference=inf, max_steps=3)
            self.assertEqual(loop.max_new_tokens, 512)

            with patch.object(computer, "take_screenshot", return_value=fake_shot):
                res = loop.run("Take a screenshot of the desktop", prefill_thought=False)

            self.assertEqual(inf.calls[0]["max_new_tokens"], 512)
            self.assertEqual(len(inf.calls), 2)
            self.assertEqual(inf.calls[1]["image_base64"], "iVBORw0KGgoFakeShot")
            self.assertIn("<|vision_start|><|image|><|vision_end|>", inf.calls[1]["prompt"])
            self.assertEqual(res["final_response"], "Captured the screen cleanly.")

            # Custom max_new_tokens works as well
            inf2 = _RecordingInference(["Done."])
            loop2 = FridayAgentLoop(computer=computer, inference=inf2, max_steps=1, max_new_tokens=768)
            loop2.run("Quick test", prefill_thought=False)
            self.assertEqual(inf2.calls[0]["max_new_tokens"], 768)


class TestLlamaCppEngineImprovements(unittest.TestCase):
    def test_inference_lock_serializes_concurrent_calls(self):
        engine = LlamaCppInferenceEngine(backend="mock", dry_run=True)
        self.assertTrue(hasattr(engine, "_inference_lock"))

        active = 0
        max_concurrent = 0
        counter_lock = threading.Lock()

        def slow_mock(prompt, max_new_tokens):
            nonlocal active, max_concurrent
            with counter_lock:
                active += 1
                max_concurrent = max(max_concurrent, active)
            time.sleep(0.03)
            with counter_lock:
                active -= 1
            return {"text": f"ok:{prompt}"}

        engine._generate_mock = slow_mock

        results = []

        def worker(idx):
            results.append(engine.generate(f"p{idx}", max_new_tokens=8)["text"])

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(max_concurrent, 1)
        self.assertEqual(len(results), 4)

    def test_generate_server_image_marker_alignment(self):
        engine = LlamaCppInferenceEngine(backend="mock", dry_run=True)
        captured_payloads = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def __iter__(self):
                yield b'data: {"content": "ok", "stop": true, "timings": {"prompt_n": 4, "predicted_n": 1}}\n'

        def fake_urlopen(req, timeout=45):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp()

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "frame.png"
            img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")

            with patch.object(llamacpp_engine.urllib.request, "urlopen", side_effect=fake_urlopen):
                # Case 1: replaces <|vision_start|><|image|><|vision_end|> with [img-10]
                engine._generate_server(
                    "Describe <|vision_start|><|image|><|vision_end|> now.",
                    max_new_tokens=16,
                    temperature=0.1,
                    top_p=0.9,
                    image_path=str(img_path),
                )
                # Case 2: prepends [img-10]\n when no [img- marker exists
                engine._generate_server(
                    "Describe this image.",
                    max_new_tokens=16,
                    temperature=0.1,
                    top_p=0.9,
                    image_path=str(img_path),
                )

        self.assertEqual(captured_payloads[0]["prompt"], "Describe [img-10] now.")
        self.assertEqual(captured_payloads[0]["image_data"][0]["id"], 10)
        self.assertEqual(captured_payloads[1]["prompt"], "[img-10]\nDescribe this image.")
        self.assertEqual(captured_payloads[1]["image_data"][0]["id"], 10)

    def test_cli_generate_only_forwards_image_path(self):
        seen_kwargs = {}

        class _FakeEngine:
            def __init__(self, backend="auto", dry_run=False):
                pass

            def load(self, **kwargs):
                return self

            def generate(self, prompt, max_new_tokens=128, **kwargs):
                seen_kwargs["prompt"] = prompt
                seen_kwargs["max_new_tokens"] = max_new_tokens
                seen_kwargs.update(kwargs)
                return {
                    "text": "ok",
                    "prefill_tokens_per_sec": 100.0,
                    "prompt_tokens": 5,
                    "decode_tokens_per_sec": 50.0,
                    "completion_tokens": 2,
                    "total_latency_sec": 0.1,
                }

        argv = [
            "llamacpp_engine.py",
            "--backend", "mock",
            "--dry-run",
            "--generate-only",
            "--prompt", "Describe image",
            "--image", "/tmp/sample.png",
        ]
        with patch.object(sys, "argv", argv), \
             patch.object(llamacpp_engine, "LlamaCppInferenceEngine", _FakeEngine), \
             patch("sys.stdout", new=io.StringIO()):
            llamacpp_engine.main()

        self.assertEqual(seen_kwargs.get("image_path"), "/tmp/sample.png")


if __name__ == "__main__":
    unittest.main()

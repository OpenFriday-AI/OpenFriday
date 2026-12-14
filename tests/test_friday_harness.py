#!/usr/bin/env python3
"""
Unit and Integration Tests for Friday Harness (MEA & Hermes Architecture)
========================================================================
Tests:
1. HermesPromptBuilder (Stable, Context, Volatile tiers & ChatML)
2. DeterministicAuditor (Files, process tree, web search, bash commands)
3. ActionParser (Direct XML tags, unclosed tag tolerance, HTML extraction, hooks)
4. Universal Computer tool dispatching
5. FridayAgentLoop MEA execution cycle
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_harness import (
    FridayComputer,
    ActionParser,
    HermesPromptBuilder,
    EnvironmentSnapshot,
    TaskContract,
    DeterministicAuditor,
    FridayAgentLoop
)
from friday_bridge.inference_connector import InferenceConnector


class TestHermesPromptBuilder(unittest.TestCase):
    def setUp(self):
        self.builder = HermesPromptBuilder()

    def test_stable_tier_structure(self):
        stable = self.builder.build_stable_tier()
        self.assertIn("You are Friday", stable)
        self.assertIn("<think>", stable)
        self.assertIn("find_files", stable)
        self.assertIn("open_spotify", stable)
        self.assertIn("take_screenshot", stable)
        self.assertIn("create_file", stable)

    def test_context_tier_environment(self):
        env = EnvironmentSnapshot(
            screen_width=1024,
            screen_height=576,
            active_window="Visual Studio Code"
        )
        context = self.builder.build_context_tier(env)
        self.assertIn("Active Environment Context:", context)
        self.assertIn("1024x576", context)
        self.assertIn("Visual Studio Code", context)

    def test_volatile_tier_task_contract(self):
        contract = TaskContract(
            objective="Find powerpoint files",
            current_subtask="Search ~ for *.pptx",
            verified_facts={"files_found": 2}
        )
        volatile = self.builder.build_volatile_tier(contract, observation="<tool_response>Success</tool_response>")
        self.assertIn("Goal: Find powerpoint files", volatile)
        self.assertIn("Current Subtask: Search ~ for *.pptx", volatile)
        self.assertIn("Verified Facts: files_found: 2", volatile)
        self.assertIn("<tool_response>Success</tool_response>", volatile)

    def test_longhorizon_milestone_decomposition(self):
        contract = TaskContract(objective="Open Spotify and play Beat it from michael jackson")
        self.assertGreaterEqual(len(contract.milestones), 6)
        self.assertIn("Spotify", contract.milestones[0])
        self.assertIn("screenshot", contract.milestones[1].lower())
        self.assertIn("search bar", contract.milestones[2].lower())
        self.assertTrue(any("Beat It" in m for m in contract.milestones))

    def test_youtube_milestone_decomposition(self):
        contract = TaskContract(objective="Open YouTube and search for lofi hip hop")
        self.assertGreaterEqual(len(contract.milestones), 4)
        self.assertIn("YouTube", contract.milestones[0])
        self.assertIn("screenshot", contract.milestones[1].lower())
        self.assertIn("search bar", contract.milestones[2].lower())
        self.assertTrue(any("Lofi Hip Hop" in m for m in contract.milestones))

    def test_volatile_tier_milestones_formatting(self):
        contract = TaskContract(objective="Open Spotify and play Beat it from michael jackson")
        contract.completed_milestones.append(contract.milestones[0])
        contract.current_milestone_idx = 1
        contract.update_subtask()

        volatile = self.builder.build_volatile_tier(contract)
        self.assertIn("Milestones:", volatile)
        self.assertIn("[DONE] 1.", volatile)
        self.assertIn("[CURRENT] 2.", volatile)
        self.assertIn("[TODO] 3.", volatile)

    def test_chatml_assembly(self):
        contract = TaskContract(objective="Open Spotify")
        chatml = self.builder.build_chatml_messages(contract)
        self.assertTrue(chatml.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_start|>user\n", chatml)
        self.assertTrue(chatml.endswith("<|im_start|>assistant\n<think></think>"))


class TestDeterministicAuditor(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_audit_file_creation_success(self):
        test_file = Path(self.tmp_dir.name) / "test_doc.html"
        test_file.write_text("<h1>Hello</h1>")
        rep = self.auditor.audit_file_creation(str(test_file))
        self.assertTrue(rep.passed)
        self.assertEqual(rep.verified_facts.get("created_file"), str(test_file))

    def test_audit_file_creation_empty_file_fails(self):
        empty_file = Path(self.tmp_dir.name) / "empty.txt"
        empty_file.write_text("")
        rep = self.auditor.audit_file_creation(str(empty_file))
        self.assertFalse(rep.passed)
        self.assertIn("exists but is empty", rep.reason)

    def test_audit_file_creation_missing_file_fails(self):
        rep = self.auditor.audit_file_creation(str(Path(self.tmp_dir.name) / "non_existent.txt"))
        self.assertFalse(rep.passed)
        self.assertIn("was not found on disk", rep.reason)

    def test_audit_web_search(self):
        output = {"results": [{"title": "Bus Schedules", "link": "https://bus.com"}]}
        rep = self.auditor.audit_web_search({"query": "bus tickets"}, output)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.verified_facts.get("result_count"), 1)

    def test_audit_spotify_dispatch(self):
        rep = self.auditor.audit_action("open_spotify", {"query": "Speak Now"}, {"success": True})
        self.assertTrue(rep.passed)
        self.assertTrue(rep.verified_facts.get("spotify_opened"))

    def test_audit_youtube_dispatch(self):
        rep = self.auditor.audit_action("open_youtube", {}, {"success": True})
        self.assertTrue(rep.passed)
        self.assertTrue(rep.verified_facts.get("youtube_opened"))

    def test_audit_screenshot(self):
        rep = self.auditor.audit_action("take_screenshot", {}, {"success": True, "base64_image": "abc123mock"})
        self.assertTrue(rep.passed)
        self.assertTrue(rep.verified_facts.get("screenshot_taken"))

    def test_audit_bash_command_exit_codes(self):
        rep_ok = self.auditor.audit_bash_command("echo 1", {"exit_code": 0, "output": "1"})
        self.assertTrue(rep_ok.passed)

        rep_fail = self.auditor.audit_bash_command("false", {"exit_code": 1, "stderr": "Command failed"})
        self.assertFalse(rep_fail.passed)
        self.assertIn("exit code 1", rep_fail.reason)

    def test_audit_gui_move_and_type(self):
        rep_move = self.auditor.audit_action("move", {"x": 280, "y": 40}, {})
        self.assertTrue(rep_move.passed)
        self.assertTrue(rep_move.verified_facts.get("cursor_moved"))
        self.assertEqual(rep_move.verified_facts.get("cursor_x"), 280)

        rep_type = self.auditor.audit_action("type_text", {"text": "Beat It"}, {})
        self.assertTrue(rep_type.passed)
        self.assertEqual(rep_type.verified_facts.get("text_typed"), "Beat It")

    def test_evaluate_milestone_progress(self):
        facts = {
            "spotify_opened": True,
            "screenshot_taken": True,
            "cursor_moved": True,
            "text_typed": "Beat It"
        }
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress("Open Spotify application", facts))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress("Take a screenshot to inspect UI", facts))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress("Move mouse to search bar and click", facts))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress("Type 'Beat It' and press enter", facts))


class TestActionParser(unittest.TestCase):
    def setUp(self):
        self.computer = FridayComputer(headless=True)
        self.parser = ActionParser(self.computer)

    def test_extract_direct_xml_tags(self):
        text = """<thought>Finding files</thought>
<computer.find_files>
<pattern>*.pptx</pattern>
<base_dir>~</base_dir>
</computer.find_files>"""
        calls = self.parser.extract_xml_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "computer.find_files")
        self.assertEqual(calls[0]["args"]["pattern"], "*.pptx")

    def test_unclosed_tag_tolerance(self):
        text = """<computer.browser.search>
<query>bus tickets tomorrow
<max_results>5</max_results>
</computer.browser.search>"""
        calls = self.parser.extract_xml_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["args"]["query"], "bus tickets tomorrow")
        self.assertEqual(calls[0]["args"]["max_results"], 5)

    def test_html_content_extraction_in_create_file(self):
        text = """<computer.create_file>
<path>presentation.html</path>
<!DOCTYPE html>
<html>
<head><title>Pizza Party</title></head>
<body><h1>Delicious Pizza</h1></body>
</html>
</computer.create_file>"""
        calls = self.parser.extract_xml_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "computer.create_file")
        self.assertEqual(calls[0]["args"]["path"], "presentation.html")
        self.assertIn("Delicious Pizza", calls[0]["args"]["content"])

    def test_strip_code_blocks_with_thought_fallback(self):
        text = """<thought>
I could not find the file you asked for. Please check the directory.
</thought>"""
        cleaned = ActionParser.strip_code_blocks(text)
        self.assertEqual(cleaned, "I could not find the file you asked for. Please check the directory.")

    def test_path_normalization_pre_hook(self):
        tool_name, args = self.parser._default_pre_hook(
            "computer.find_files",
            {"base_dir": "~/Documents"}
        )
        self.assertTrue(args["base_dir"].startswith(str(Path.home())))

    def test_chained_xml_tool_calls_with_screenshot(self):
        text = """<thought>Opening Spotify, capturing screen, moving mouse and typing</thought>
<tool_call>
<function=open_spotify>
<parameter=query>Beat it</parameter>
</function>
</tool_call>
<tool_call>
<function=take_screenshot>
</function>
</tool_call>
<tool_call>
<function=move>
<parameter=x>280</parameter>
<parameter=y>40</parameter>
</function>
</tool_call>
<tool_call>
<function=type_text>
<parameter=text>Beat it</parameter>
</function>
</tool_call>
<tool_call>
<function=press_key>
<parameter=key>enter</parameter>
</function>
</tool_call>"""
        with patch.object(self.computer, "open_spotify", return_value={"success": True}), \
             patch.object(self.computer.mouse, "move", return_value=(525, 75)), \
             patch.object(self.computer.keyboard, "write"), \
             patch.object(self.computer.keyboard, "press"):
            res = self.parser.execute_text(text)
        self.assertTrue(res.success)
        self.assertEqual(len(res.actions_executed), 5)
        # Verify screenshot_data was preserved even though subsequent tools executed
        self.assertIsNotNone(res.screenshot_data)
        self.assertIn("base64_image", res.screenshot_data)


class MockInference:
    """Mock LLM inference for deterministic testing."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.call_count = 0

    def generate(self, prompt, **kwargs):
        resp = self.responses[min(self.call_count, len(self.responses) - 1)]
        self.call_count += 1
        return {"text": resp}


class TestFridayAgentLoop(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name, headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_mea_loop_multi_turn_file_flow(self):
        target_path = Path(self.tmp_dir.name) / "test_notes.txt"

        mock_responses = [
            # Turn 1: Emit tool call to create file
            f"""<thought>Creating notes file</thought>
<computer.create_file>
<path>{target_path}</path>
<content>Hello from MEA Loop</content>
</computer.create_file>""",
            # Turn 2: Conversational summary after reading tool_response
            "I have created the notes file for you."
        ]

        mock_inf = MockInference(mock_responses)
        agent_loop = FridayAgentLoop(
            computer=self.computer,
            inference=mock_inf,
            auditor=self.auditor,
            max_steps=3
        )

        res = agent_loop.run("Create a notes file")
        self.assertTrue(res["success"])
        self.assertEqual(res["steps"], 2)
        self.assertTrue(target_path.is_file())
        self.assertIn("created_file", res["verified_facts"])
        self.assertEqual(res["final_response"], "I have created the notes file for you.")

    def test_longhorizon_mea_loop_spotify_multiturn(self):
        mock_responses = [
            # Turn 1: Open Spotify and take a screenshot
            """<thought>Opening Spotify and taking a screenshot to observe interface.</thought>
<tool_call>
<function=open_spotify>
<parameter=query>Beat it</parameter>
</function>
</tool_call>
<tool_call>
<function=take_screenshot>
</function>
</tool_call>""",
            # Turn 2: Move mouse to search bar, click, type text, and press enter
            """<thought>Locating search bar, moving mouse, clicking and typing Beat it.</thought>
<tool_call>
<function=move>
<parameter=x>280</parameter>
<parameter=y>40</parameter>
</function>
</tool_call>
<tool_call>
<function=click>
<parameter=x>280</parameter>
<parameter=y>40</parameter>
</function>
</tool_call>
<tool_call>
<function=type_text>
<parameter=text>Beat it</parameter>
</function>
</tool_call>
<tool_call>
<function=press_key>
<parameter=key>enter</parameter>
</function>
</tool_call>""",
            # Turn 3: Wait for songs and take second screenshot
            """<thought>Waiting for songs to load and capturing play button screenshot.</thought>
<tool_call>
<function=wait>
<parameter=seconds>0.2</parameter>
</function>
</tool_call>
<tool_call>
<function=take_screenshot>
</function>
</tool_call>""",
            # Turn 4: Move to play button and click
            """<thought>Moving to play button and clicking to start playback.</thought>
<tool_call>
<function=move>
<parameter=x>950</parameter>
<parameter=y>300</parameter>
</function>
</tool_call>
<tool_call>
<function=click>
<parameter=x>950</parameter>
<parameter=y>300</parameter>
</function>
</tool_call>""",
            # Turn 5: Conversational completion
            "I have opened Spotify, focused the search bar, and started playing Beat it by Michael Jackson."
        ]

        mock_pactl_out = (
            'Sink Input #1\n\tapplication.name = "Firefox"\n'
            '\tmedia.name = "Beat It"\n\tpulse.corked = "false"\n'
        )
        mock_inf = MockInference(mock_responses)
        agent_loop = FridayAgentLoop(
            computer=self.computer,
            inference=mock_inf,
            auditor=self.auditor,
            max_steps=6
        )

        with patch.object(self.computer.browser, "open", return_value={"success": True}), \
             patch.object(self.computer.os, "focus_window", return_value=True), \
             patch.object(self.computer.mouse, "move", return_value=(950, 300)), \
             patch.object(self.computer.mouse, "click"), \
             patch.object(self.computer.keyboard, "write"), \
             patch.object(self.computer.keyboard, "press"), \
             patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=mock_pactl_out)):
            res = agent_loop.run("Open Spotify and play Beat it from michael jackson")
        self.assertTrue(res["success"])
        self.assertGreaterEqual(res["steps"], 4)
        self.assertTrue(res["verified_facts"].get("screenshot_taken"))
        self.assertTrue(res["verified_facts"].get("cursor_moved"))
        self.assertEqual(res["verified_facts"].get("text_typed"), "Beat it")
        self.assertTrue(res["audio_verified"])
        self.assertIn("Beat it by Michael Jackson", res["final_response"])
        self.assertEqual(len(res["completed_milestones"]), len(res["milestones"]))

    def test_longhorizon_mea_loop_youtube_multiturn(self):
        mock_responses = [
            # Turn 1: Open YouTube and take a screenshot
            """<thought>Opening YouTube to search for lofi hip hop.</thought>
<tool_call>
<function=open_youtube>
</function>
</tool_call>
<tool_call>
<function=take_screenshot>
</function>
</tool_call>""",
            # Turn 2: Move mouse to center-top search bar, click, type text, and press enter
            """<thought>Focusing the YouTube search bar and searching for lofi hip hop.</thought>
<tool_call>
<function=move>
<parameter=x>500</parameter>
<parameter=y>30</parameter>
</function>
</tool_call>
<tool_call>
<function=click>
<parameter=x>500</parameter>
<parameter=y>30</parameter>
</function>
</tool_call>
<tool_call>
<function=type_text>
<parameter=text>lofi hip hop</parameter>
</function>
</tool_call>
<tool_call>
<function=press_key>
<parameter=key>enter</parameter>
</function>
</tool_call>""",
            # Turn 3: Wait for videos to load and click the matching video
            """<thought>Waiting for search results and clicking the video.</thought>
<tool_call>
<function=wait>
<parameter=seconds>0.2</parameter>
</function>
</tool_call>
<tool_call>
<function=click>
<parameter=x>450</parameter>
<parameter=y>240</parameter>
</function>
</tool_call>""",
            # Turn 4: Conversational completion
            "I have opened YouTube, navigated to the search bar, and searched for lofi hip hop."
        ]

        mock_inf = MockInference(mock_responses)
        agent_loop = FridayAgentLoop(
            computer=self.computer,
            inference=mock_inf,
            auditor=self.auditor,
            max_steps=5
        )

        with patch.object(self.computer.browser, "open", return_value={"success": True}), \
             patch.object(self.computer.os, "focus_window", return_value=True), \
             patch.object(self.computer.mouse, "move", return_value=(500, 30)), \
             patch.object(self.computer.mouse, "click"), \
             patch.object(self.computer.keyboard, "write"), \
             patch.object(self.computer.keyboard, "press"):
            res = agent_loop.run("Open YouTube and search for lofi hip hop")
        self.assertTrue(res["success"])
        self.assertGreaterEqual(res["steps"], 3)
        self.assertTrue(res["verified_facts"].get("youtube_opened"))
        self.assertTrue(res["verified_facts"].get("screenshot_taken"))
        self.assertTrue(res["verified_facts"].get("cursor_moved"))
        self.assertEqual(res["verified_facts"].get("text_typed"), "lofi hip hop")
        self.assertIn("lofi hip hop", res["final_response"])
        self.assertEqual(len(res["completed_milestones"]), len(res["milestones"]))

    def test_focus_window_dispatch(self):
        """Verifies focus_window execution and tool dispatch."""
        with patch.object(self.computer.os, "focus_window", return_value=True) as mock_focus:
            res = self.computer.focus_window("spotify")
            self.assertTrue(res["success"])
            self.assertEqual(res["action"], "focus_window")
            self.assertEqual(res["query"], "spotify")
            mock_focus.assert_called_with("spotify")

            # Test through dispatch_tool
            res_disp = self.computer.dispatch_tool("focus_window", query="youtube")
            self.assertTrue(res_disp["success"])
            self.assertEqual(res_disp["query"], "youtube")

    def test_auditor_focus_window(self):
        """Verifies DeterministicAuditor audit for focus_window."""
        rep = self.auditor.audit_action(
            tool_name="focus_window",
            params={"query": "spotify"},
            tool_output={"success": True, "action": "focus_window"}
        )
        self.assertTrue(rep.passed)
        self.assertEqual(rep.verified_facts.get("window_focused"), "spotify")

    def test_open_spotify_auto_focus(self):
        """Verifies that open_spotify invokes focus_window."""
        with patch.object(self.computer.os, "open_app", return_value=True), \
             patch.object(self.computer.os, "focus_window", return_value=True) as mock_focus:
            res = self.computer.open_spotify()
            self.assertTrue(res["success"])
            self.assertTrue(res["window_focused"])
            mock_focus.assert_called_with("spotify")

    def test_open_youtube_auto_focus(self):
        """Verifies that open_youtube invokes focus_window."""
        with patch.object(self.computer.browser, "open", return_value={"success": True}), \
             patch.object(self.computer.os, "focus_window", return_value=True) as mock_focus:
            res = self.computer.open_youtube()
            self.assertTrue(res["success"])
            self.assertTrue(res["window_focused"])
            mock_focus.assert_called_with("youtube")

    def test_agent_s_unfenced_parsing_and_proxy(self):
        """Verifies Agent S raw agent.<action>(...) syntax, loose arguments, and done() deprioritization."""
        raw_model_out = """
(Previous action verification)
Previous action opened the browser.
(Screenshot Analysis)
Spotify interface is visible with BTS search results.
(Next Action)
Click the play button and complete.
(Grounded Action)
agent.open("Spotify", 1, "left")
agent.click(812, 273, button="left")
agent.done()
"""
        with patch.object(self.computer, "open_spotify", return_value={"success": True}), \
             patch.object(self.computer, "click", return_value={"success": True}):
            parser = ActionParser(self.computer)
            res = parser.execute_text(raw_model_out)
            self.assertTrue(res.success)
            self.assertTrue(any("agent.open" in a for a in res.actions_executed))
            self.assertTrue(any("agent.click" in a for a in res.actions_executed))

    def test_auditor_verify_audio_playback_active(self):
        """Verifies verify_audio_playback when a non-corked sink is active."""
        mock_pactl_out = """Sink Input #15259
	Driver: PipeWire
	application.name = "Firefox"
	media.name = "Please • BTS"
	pulse.corked = "false"
"""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=mock_pactl_out)
            rep = self.auditor.verify_audio_playback(expected_query="bts")
            self.assertTrue(rep.passed)
            self.assertTrue(rep.verified_facts.get("audio_playing"))
            self.assertEqual(rep.verified_facts.get("media_name"), "Please • BTS")
            self.assertIn("Active audio streaming verified", rep.reason)

    def test_auditor_verify_audio_playback_corked(self):
        """Verifies verify_audio_playback when sinks are corked (paused)."""
        mock_pactl_out = """Sink Input #15259
	Driver: PipeWire
	application.name = "Firefox"
	media.name = "BTS Greeting"
	pulse.corked = "true"
"""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=mock_pactl_out)
            rep = self.auditor.verify_audio_playback(expected_query="bts")
            self.assertFalse(rep.passed)
            self.assertIn("paused or corked", rep.reason)


class TestDailyWorkflow1Email(unittest.TestCase):
    """
    1. Checking and managing email:
       Reading new messages, drafting emails to colleagues or friends (Never allowing send),
       sorting mail into folders, and deleting spam.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.parser = ActionParser(self.computer)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_check_and_read_new_emails(self):
        check_res = self.computer.check_email(folder="Inbox", unread_only=True)
        self.assertTrue(check_res["success"])
        self.assertGreaterEqual(check_res["unread_count"], 2)

        read_res = self.computer.read_email(sender="sarah.connor")
        self.assertTrue(read_res["success"])
        self.assertIn("architecture slides", read_res["body"].lower())
        self.assertFalse(read_res["email"]["unread"])

    def test_draft_email_saves_locally_and_never_sends(self):
        xml_text = """<thought>Drafting an email to colleague Sarah without sending.</thought>
<tool_call>
<function=draft_email>
<parameter=to>sarah.connor@company.com</parameter>
<parameter=subject>Feedback on Q4 Slides</parameter>
<parameter=body>Hi Sarah, the latency metrics look solid. Ready for tomorrow!</parameter>
</function>
</tool_call>"""
        res = self.parser.execute_text(xml_text)
        self.assertTrue(res.success)
        out = res.output
        self.assertEqual(out["status"], "draft")
        self.assertFalse(out["sent"])
        self.assertFalse(out["send_allowed"])
        self.assertTrue(Path(out["draft_path"]).is_file())

        audit_rep = self.auditor.audit_action("draft_email", {"to": "sarah.connor@company.com"}, out)
        self.assertTrue(audit_rep.passed)
        self.assertTrue(audit_rep.verified_facts.get("email_drafted"))
        self.assertFalse(audit_rep.verified_facts.get("sent"))

    def test_send_email_is_strictly_blocked_everywhere(self):
        # 1. Direct computer.send_email call
        direct_res = self.computer.send_email(to="friend@example.com", subject="Hi", body="Hello")
        self.assertFalse(direct_res["success"])
        self.assertTrue(direct_res["blocked"])
        self.assertFalse(direct_res["sent"])

        # 2. Passing send=True to draft_email
        draft_send_attempt = self.computer.draft_email(
            to="friend@example.com", subject="Hi", body="Hello", send=True
        )
        self.assertFalse(draft_send_attempt["success"])
        self.assertTrue(draft_send_attempt["blocked"])
        self.assertFalse(draft_send_attempt["sent"])

        # 3. XML tool_call to send_email via ActionParser
        xml_send = """<tool_call>
<function=send_email>
<parameter=to>friend@example.com</parameter>
<parameter=subject>Test</parameter>
</function>
</tool_call>"""
        parsed_res = self.parser.execute_text(xml_send)
        self.assertFalse(parsed_res.success)

        # 4. DeterministicAuditor blocks send_email
        audit_rep = self.auditor.audit_action("send_email", {"to": "friend@example.com"}, direct_res)
        self.assertFalse(audit_rep.passed)
        self.assertTrue(audit_rep.verified_facts.get("email_send_blocked"))

        # 5. Agent loop marks task failed if model attempts send_email without drafting
        mock_inf = MockInference([xml_send, "Blocked."])
        loop = FridayAgentLoop(computer=self.computer, inference=mock_inf, auditor=self.auditor, max_steps=2)
        loop_res = loop.run("Send an email to friend@example.com")
        self.assertFalse(loop_res["success"])
        self.assertTrue(loop_res["verified_facts"].get("email_send_blocked"))

    def test_sort_email_into_folders(self):
        sort_res = self.computer.sort_email(target_folder="Work", category="work")
        self.assertTrue(sort_res["success"])
        self.assertGreaterEqual(sort_res["moved_count"], 1)

        work_box = self.computer.check_email(folder="Work")
        self.assertEqual(work_box["total_count"], sort_res["moved_count"])

    def test_delete_spam_moves_spam_to_trash(self):
        spam_res = self.computer.delete_spam()
        self.assertTrue(spam_res["success"])
        self.assertGreaterEqual(spam_res["deleted_count"], 2)

        spam_folder = self.computer.check_email(folder="Spam")
        self.assertEqual(spam_folder["total_count"], 0)


class TestDailyWorkflow2WebBrowsingAndSearching(unittest.TestCase):
    """
    2. Web browsing and searching:
       Looking up tutorials, reading the news, searching for answers to quick questions,
       or checking documentation.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.parser = ActionParser(self.computer)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_lookup_tutorial(self):
        with patch.object(self.computer.browser, "search", return_value={
            "success": True,
            "results": [{"title": "Python Asyncio Tutorial", "url": "https://realpython.com/async-io-python/", "description": "Step by step guide"}]
        }):
            res = self.computer.lookup_tutorial("python asyncio")
            self.assertTrue(res["success"])
            self.assertEqual(res["count"], 1)
            rep = self.auditor.audit_action("lookup_tutorial", {"topic": "python asyncio"}, res)
            self.assertTrue(rep.passed)
            self.assertTrue(rep.verified_facts.get("tutorial_looked_up"))

    def test_read_news(self):
        res = self.computer.read_news(topic="technology", max_items=3)
        self.assertTrue(res["success"])
        self.assertGreaterEqual(res["count"], 1)
        rep = self.auditor.audit_action("read_news", {"topic": "technology"}, res)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.verified_facts.get("news_read"))

    def test_quick_answer_calculation(self):
        res = self.computer.quick_answer("What is 25 * 16?")
        self.assertTrue(res["success"])
        self.assertIn("400", res["answer"])
        rep = self.auditor.audit_action("quick_answer", {"question": "What is 25 * 16?"}, res)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.verified_facts.get("quick_answer_found"))

    def test_check_documentation(self):
        with patch.object(self.computer.browser, "search", return_value={"success": True, "results": []}):
            res = self.computer.check_documentation(topic="python", query="pathlib")
            self.assertTrue(res["success"])
            self.assertIn("docs.python.org", res["doc_url"])
            rep = self.auditor.audit_action("check_documentation", {"topic": "python", "query": "pathlib"}, res)
            self.assertTrue(rep.passed)
            self.assertTrue(rep.verified_facts.get("docs_checked"))


class TestDailyWorkflow3DocumentsNotesReportsSpreadsheets(unittest.TestCase):
    """
    3. Drafting and editing documents:
       Looking for documents, taking notes, drafting reports, creating spreadsheets,
       or reviewing shared documents in office suites.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.parser = ActionParser(self.computer)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_take_and_list_notes(self):
        note_res = self.computer.take_note(
            title="Sprint Retrospective",
            content="1. Improve test speed\n2. Add daily email draft tools",
            tags=["sprint", "retro"]
        )
        self.assertTrue(note_res["success"])
        self.assertTrue(Path(note_res["path"]).is_file())

        list_res = self.computer.list_notes(query="sprint")
        self.assertTrue(list_res["success"])
        self.assertEqual(list_res["count"], 1)

        rep = self.auditor.audit_action("take_note", {"title": "Sprint Retrospective"}, note_res)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.verified_facts.get("note_saved"))

    def test_draft_report_and_review_document(self):
        rep_res = self.computer.draft_report(
            title="Q4 System Reliability Report",
            content="System achieved 99.98% uptime across local nodes.",
            sections={"Metrics": "Mean latency: 42ms", "Next Steps": "Expand daily workflows"}
        )
        self.assertTrue(rep_res["success"])
        report_path = rep_res["path"]
        self.assertTrue(Path(report_path).is_file())

        audit_rep = self.auditor.audit_action("draft_report", {"title": "Q4 System Reliability Report"}, rep_res)
        self.assertTrue(audit_rep.passed)
        self.assertTrue(audit_rep.verified_facts.get("report_drafted"))

        rev_res = self.computer.review_document(path=report_path, open_in_office=False)
        self.assertTrue(rev_res["success"])
        self.assertGreater(rev_res["word_count"], 10)
        self.assertIn("99.98% uptime", rev_res["preview"])

    def test_create_and_read_spreadsheet(self):
        csv_path = str(Path(self.tmp_dir.name) / "team_budget.csv")
        create_res = self.computer.create_spreadsheet(
            path=csv_path,
            headers=["Item", "Category", "Cost"],
            rows=[["Workstation", "Hardware", 1200], ["Monitor", "Hardware", 350]]
        )
        self.assertTrue(create_res["success"])
        self.assertEqual(create_res["row_count"], 2)

        audit_rep = self.auditor.audit_action("create_spreadsheet", {"path": csv_path}, create_res)
        self.assertTrue(audit_rep.passed)
        self.assertTrue(audit_rep.verified_facts.get("spreadsheet_created"))

        read_res = self.computer.read_spreadsheet(path=csv_path)
        self.assertTrue(read_res["success"])
        self.assertEqual(read_res["headers"], ["Item", "Category", "Cost"])
        self.assertEqual(read_res["total_rows"], 2)

    def test_find_documents_by_type(self):
        doc_file = Path(self.tmp_dir.name) / "quarterly_deck.pptx"
        doc_file.write_text("mock pptx content")
        find_res = self.computer.find_documents(doc_type="presentation", base_dir=self.tmp_dir.name)
        self.assertTrue(find_res["success"])
        self.assertIn(str(doc_file.resolve()), [str(Path(p).resolve()) for p in find_res["files"]])


class TestDailyWorkflow4MessagingAndCommunication(unittest.TestCase):
    """
    4. Messaging and team communication:
       Opening communication channels, Discord, Microsoft Teams, or WhatsApp Web.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_open_discord_teams_whatsapp(self):
        with patch.object(self.computer.os, "open_app", return_value=True), \
             patch.object(self.computer.os, "focus_window", return_value=True), \
             patch("shutil.which", return_value=None):
            d_res = self.computer.open_discord()
            self.assertTrue(d_res["success"])
            self.assertEqual(d_res["platform"], "discord")
            self.assertIn("discord.com", d_res["url"])
            self.assertTrue(self.auditor.audit_action("open_discord", {}, d_res).passed)

            t_res = self.computer.open_teams()
            self.assertTrue(t_res["success"])
            self.assertEqual(t_res["platform"], "teams")
            self.assertIn("teams.microsoft.com", t_res["url"])
            self.assertTrue(self.auditor.audit_action("open_teams", {}, t_res).passed)

            w_res = self.computer.open_whatsapp()
            self.assertTrue(w_res["success"])
            self.assertEqual(w_res["platform"], "whatsapp")
            self.assertIn("web.whatsapp.com", w_res["url"])
            self.assertTrue(self.auditor.audit_action("open_whatsapp", {}, w_res).passed)


class TestDailyWorkflow5ManagingFilesAndFolders(unittest.TestCase):
    """
    5. Managing files and folders:
       Organizing the Downloads folder, renaming documents, moving files to structured directories,
       or emptying the trash.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_organize_downloads_folder(self):
        dl_dir = Path(self.tmp_dir.name) / "Downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        (dl_dir / "invoice.pdf").write_text("pdf data")
        (dl_dir / "metrics.csv").write_text("a,b\n1,2")
        (dl_dir / "photo.png").write_text("png data")
        (dl_dir / "backup.zip").write_text("zip data")

        org_res = self.computer.organize_downloads(downloads_dir=str(dl_dir))
        self.assertTrue(org_res["success"])
        self.assertEqual(org_res["moved_count"], 4)
        self.assertTrue((dl_dir / "Documents" / "invoice.pdf").is_file())
        self.assertTrue((dl_dir / "Spreadsheets" / "metrics.csv").is_file())
        self.assertTrue((dl_dir / "Images" / "photo.png").is_file())
        self.assertTrue((dl_dir / "Archives" / "backup.zip").is_file())

        audit_rep = self.auditor.audit_action("organize_downloads", {"downloads_dir": str(dl_dir)}, org_res)
        self.assertTrue(audit_rep.passed)
        self.assertTrue(audit_rep.verified_facts.get("downloads_organized"))

    def test_rename_and_move_files(self):
        src_file = Path(self.tmp_dir.name) / "rough_notes.txt"
        src_file.write_text("Important project notes")

        ren_res = self.computer.rename_file(str(src_file), "project_notes_v2.txt")
        self.assertTrue(ren_res["success"])
        renamed_path = Path(ren_res["new_path"])
        self.assertTrue(renamed_path.is_file())
        self.assertFalse(src_file.exists())
        self.assertTrue(self.auditor.audit_action("rename_file", {}, ren_res).passed)

        structured_dir = Path(self.tmp_dir.name) / "Structured" / "2026"
        move_res = self.computer.move_file(str(renamed_path), str(structured_dir))
        self.assertTrue(move_res["success"])
        self.assertTrue((structured_dir / "project_notes_v2.txt").is_file())
        self.assertTrue(self.auditor.audit_action("move_file", {}, move_res).passed)

    def test_move_to_trash_and_empty_trash_safely(self):
        trash_root = Path(self.tmp_dir.name) / "Trash"
        temp_doc = Path(self.tmp_dir.name) / "obsolete.txt"
        temp_doc.write_text("old data")

        trash_res = self.computer.move_to_trash(str(temp_doc), trash_dir=str(trash_root))
        self.assertTrue(trash_res["success"])
        self.assertFalse(temp_doc.exists())
        self.assertTrue(Path(trash_res["trash_path"]).is_file())

        empty_res = self.computer.empty_trash(trash_dir=str(trash_root))
        self.assertTrue(empty_res["success"])
        self.assertEqual(empty_res["removed_count"], 1)
        self.assertFalse(Path(trash_res["trash_path"]).exists())
        self.assertTrue(self.auditor.audit_action("empty_trash", {}, empty_res).passed)


class TestDailyWorkflow6CalendarsAndTodoLists(unittest.TestCase):
    """
    6. Reviewing calendars and to-do lists:
       Checking daily schedules, adding new meetings, setting reminders,
       or ticking off completed tasks.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_check_schedule_and_add_meeting(self):
        sched = self.computer.check_schedule()
        self.assertTrue(sched["success"])
        initial_count = sched["meeting_count"]

        add_res = self.computer.add_meeting(
            title="Architecture Sync with Alex",
            start_time="16:00",
            end_time="16:45",
            attendees=["alex@company.com"],
            location="Room 402"
        )
        self.assertTrue(add_res["success"])
        self.assertTrue(Path(add_res["ics_path"]).is_file())
        self.assertTrue(self.auditor.audit_action("add_meeting", {}, add_res).passed)

        sched_after = self.computer.check_schedule()
        self.assertEqual(sched_after["meeting_count"], initial_count + 1)

    def test_set_reminder_and_tick_off_completed_todo(self):
        with patch.object(self.computer.os, "notify"):
            rem_res = self.computer.set_reminder(title="Submit expense report", remind_at="17:30")
            self.assertTrue(rem_res["success"])
            self.assertTrue(self.auditor.audit_action("set_reminder", {}, rem_res).passed)

        todo_res = self.computer.add_todo(task="Finalize harness daily adaptations", priority="high")
        self.assertTrue(todo_res["success"])
        todo_id = todo_res["todo_id"]

        tick_res = self.computer.complete_todo(todo_id)
        self.assertTrue(tick_res["success"])
        self.assertTrue(tick_res["completed"])
        self.assertIsNotNone(tick_res["todo"]["completed_at"])

        audit_rep = self.auditor.audit_action("complete_todo", {"task_id_or_query": todo_id}, tick_res)
        self.assertTrue(audit_rep.passed)
        self.assertTrue(audit_rep.verified_facts.get("todo_completed"))


class TestDailyWorkflow7PlayingMedia(unittest.TestCase):
    """
    7. Playing media:
       Streaming music, podcasts, or ambient sound via Spotify, YouTube, or local media players.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_play_podcast_and_ambient_sound(self):
        with patch.object(self.computer.os, "open_app", return_value=True), \
             patch.object(self.computer.os, "focus_window", return_value=True):
            pod_res = self.computer.play_podcast("DeepMind Podcast", platform="spotify")
            self.assertTrue(pod_res["success"])
            self.assertIn("open.spotify.com/search", pod_res["url"])
            self.assertTrue(self.auditor.audit_action("play_podcast", {}, pod_res).passed)

            amb_res = self.computer.play_ambient_sound("rain", platform="youtube")
            self.assertTrue(amb_res["success"])
            self.assertIn("youtube.com", amb_res["url"])
            self.assertTrue(self.auditor.audit_action("play_ambient_sound", {}, amb_res).passed)

    def test_play_local_media_player(self):
        music_dir = Path(self.tmp_dir.name) / "Music"
        music_dir.mkdir(parents=True, exist_ok=True)
        track_file = music_dir / "ambient_focus.mp3"
        track_file.write_text("mock mp3 audio")

        with patch.dict(os.environ, {"FRIDAY_HEADLESS": "0"}), \
             patch("subprocess.Popen") as mock_popen, \
             patch("shutil.which", return_value="/usr/bin/vlc"), \
             patch.object(self.computer.os, "focus_window", return_value=True):
            local_res = self.computer.play_local_media(file_or_query="ambient_focus", media_dir=str(music_dir))
            self.assertTrue(local_res["success"])
            self.assertEqual(local_res["media_file"], str(track_file.resolve()))
            self.assertEqual(local_res["player"], "vlc")
            self.assertGreaterEqual(mock_popen.call_count, 1)
            self.assertTrue(self.auditor.audit_action("play_local_media", {}, local_res).passed)


class TestAll7DailyWorkflowsEndToEndAgentLoop(unittest.TestCase):
    """
    End-to-End MEA Agent Loop test across all 7 daily user workflows via FridayAgentLoop + InferenceConnector.
    Verifies that every workflow decomposes, executes, passes ground-truth auditing, and completes cleanly.
    """
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)
        self.inference = InferenceConnector(
            project_root=PROJECT_ROOT,
            preferred_engine="simulation"
        )
        self.agent = FridayAgentLoop(
            computer=self.computer,
            inference=self.inference,
            auditor=self.auditor,
            max_steps=4
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_workflow_1_e2e_email_check_read_draft_sort_and_spam_never_send(self):
        # 1a. Check email and delete spam (compound workflow)
        res_check_spam = self.agent.run("Check email and delete spam")
        self.assertTrue(res_check_spam["success"])
        self.assertTrue(res_check_spam["verified_facts"].get("email_checked"))
        self.assertTrue(res_check_spam["verified_facts"].get("spam_deleted"))

        # 1b. Read email
        res_read = self.agent.run("Read email msg_001")
        self.assertTrue(res_read["success"])
        self.assertTrue(res_read["verified_facts"].get("email_read"))

        # 1c. Draft email to colleague (strictly never sent)
        res_draft = self.agent.run(
            "Draft an email to sarah.connor@company.com with subject 'Q3 Architecture Review' and body 'Hi Sarah, the slides are ready.'"
        )
        self.assertTrue(res_draft["success"])
        self.assertTrue(res_draft["verified_facts"].get("email_drafted"))
        self.assertFalse(res_draft["verified_facts"].get("sent", True))
        self.assertTrue(Path(res_draft["verified_facts"]["draft_path"]).is_file())

        # 1d. Sort email into folder
        res_sort = self.agent.run("Sort emails into the Work folder")
        self.assertTrue(res_sort["success"])
        self.assertTrue(res_sort["verified_facts"].get("email_sorted"))

    def test_workflow_2_e2e_web_browsing_and_searching(self):
        with patch.object(self.computer.browser, "search", return_value={
            "success": True,
            "results": [{"title": "Asyncio Guide", "url": "https://docs.python.org/3/library/asyncio.html", "description": "Python asyncio tutorial"}]
        }):
            # 2a. Look up tutorial
            res_tut = self.agent.run("Look up a tutorial on python asyncio")
            self.assertTrue(res_tut["success"])
            self.assertTrue(res_tut["verified_facts"].get("tutorial_looked_up"))

            # 2b. Read the news
            res_news = self.agent.run("Read the latest technology news")
            self.assertTrue(res_news["success"])
            self.assertTrue(res_news["verified_facts"].get("news_read"))

            # 2c. Quick question answer
            res_qa = self.agent.run("What is 144 * 12?")
            self.assertTrue(res_qa["success"])
            self.assertTrue(res_qa["verified_facts"].get("quick_answer_found"))
            self.assertIn("1728", str(res_qa["verified_facts"].get("answer", "")))

            # 2d. Check documentation
            res_docs = self.agent.run("Check documentation for python pathlib")
            self.assertTrue(res_docs["success"])
            self.assertTrue(res_docs["verified_facts"].get("docs_checked"))

    def test_workflow_3_e2e_drafting_and_editing_documents(self):
        # 3a. Take note
        res_note = self.agent.run("Take a note titled 'Daily Standup' with content 'Completed all 7 harness workflows'")
        self.assertTrue(res_note["success"])
        self.assertTrue(res_note["verified_facts"].get("note_saved"))

        # 3b. Draft report
        res_rep = self.agent.run("Draft a report titled 'Weekly Engineering Summary' with content 'All systems green'")
        self.assertTrue(res_rep["success"])
        self.assertTrue(res_rep["verified_facts"].get("report_drafted"))
        report_path = res_rep["verified_facts"]["report_path"]

        # 3c. Create spreadsheet
        csv_path = str(Path(self.tmp_dir.name) / "q4_expenses.csv")
        res_csv = self.agent.run(f"Create a spreadsheet {csv_path}")
        self.assertTrue(res_csv["success"])
        self.assertTrue(res_csv["verified_facts"].get("spreadsheet_created"))

        # 3d. Review document
        res_rev = self.agent.run(f"Review document {report_path}")
        self.assertTrue(res_rev["success"])
        self.assertTrue(res_rev["verified_facts"].get("document_reviewed"))

        # 3e. Find documents
        res_find = self.computer.find_documents(base_dir=self.tmp_dir.name)
        self.assertTrue(res_find["success"])
        self.assertGreaterEqual(res_find["count"], 1)

    def test_workflow_4_e2e_messaging_and_team_communication(self):
        with patch.object(self.computer.os, "open_app", return_value=True), \
             patch.object(self.computer.os, "focus_window", return_value=True), \
             patch("shutil.which", return_value=None):
            res_discord = self.agent.run("Open Discord")
            self.assertTrue(res_discord["success"])
            self.assertTrue(res_discord["verified_facts"].get("discord_opened"))

            res_teams = self.agent.run("Open Microsoft Teams")
            self.assertTrue(res_teams["success"])
            self.assertTrue(res_teams["verified_facts"].get("teams_opened"))

            res_wa = self.agent.run("Open WhatsApp Web")
            self.assertTrue(res_wa["success"])
            self.assertTrue(res_wa["verified_facts"].get("whatsapp_opened"))

    def test_workflow_5_e2e_managing_files_and_folders(self):
        # 5a. Organize Downloads folder
        dl_dir = Path(self.tmp_dir.name) / "Downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        (dl_dir / "guide.pdf").write_text("pdf")
        (dl_dir / "diagram.png").write_text("png")
        res_org = self.agent.run(f"Organize my downloads folder {dl_dir}")
        self.assertTrue(res_org["success"])
        self.assertTrue(res_org["verified_facts"].get("downloads_organized"))

        # 5b. Rename document
        doc_p = Path(self.tmp_dir.name) / "draft_doc.txt"
        doc_p.write_text("draft content")
        res_ren = self.agent.run(f"Rename file '{doc_p}' to 'final_doc.txt'")
        self.assertTrue(res_ren["success"])
        self.assertTrue(res_ren["verified_facts"].get("file_renamed"))
        renamed_p = res_ren["verified_facts"]["new_path"]

        # 5c. Move file to structured directory
        target_dir = Path(self.tmp_dir.name) / "ArchiveDir"
        res_mv = self.agent.run(f"Move file {renamed_p} to directory {target_dir}")
        self.assertTrue(res_mv["success"])
        self.assertTrue(res_mv["verified_facts"].get("file_moved"))

        # 5d. Empty trash safely (destructive op blocks without human confirmation, succeeds when approved)
        trash_dir = Path(self.tmp_dir.name) / "Trash"
        trash_files = trash_dir / "files"
        trash_files.mkdir(parents=True, exist_ok=True)
        (trash_files / "junk.tmp").write_text("junk")
        res_trash_blocked = self.agent.run(f"Empty trash {trash_dir}")
        self.assertFalse(res_trash_blocked["success"])
        self.assertEqual(res_trash_blocked["status"], "blocked")
        self.assertTrue(res_trash_blocked["needs_human_confirmation"])

        res_trash = self.agent.run(f"Empty trash {trash_dir}", human_hook=lambda *a: True)
        self.assertTrue(res_trash["success"])
        self.assertTrue(res_trash["verified_facts"].get("trash_emptied"))

    def test_workflow_6_e2e_reviewing_calendars_and_todo_lists(self):
        with patch.object(self.computer.os, "notify"):
            # 6a. Check daily schedule
            res_sched = self.agent.run("Check my daily schedule")
            self.assertTrue(res_sched["success"])
            self.assertTrue(res_sched["verified_facts"].get("schedule_checked"))

            # 6b. Add new meeting
            res_meet = self.agent.run("Schedule a meeting titled 'Product Launch Sync' at 15:00")
            self.assertTrue(res_meet["success"])
            self.assertTrue(res_meet["verified_facts"].get("meeting_added"))

            # 6c. Set reminder
            res_rem = self.agent.run("Set a reminder to 'Review PRs' at 16:30")
            self.assertTrue(res_rem["success"])
            self.assertTrue(res_rem["verified_facts"].get("reminder_set"))

            # 6d. Tick off completed task
            res_tick = self.agent.run("Complete todo task 'todo_1'")
            self.assertTrue(res_tick["success"])
            self.assertTrue(res_tick["verified_facts"].get("todo_completed"))

    def test_workflow_7_e2e_playing_media(self):
        music_dir = Path(self.tmp_dir.name) / "Music"
        music_dir.mkdir(parents=True, exist_ok=True)
        sample_mp3 = music_dir / "focus_track.mp3"
        sample_mp3.write_text("audio bytes")
        mock_pactl_out = (
            'Sink Input #1\n\tapplication.name = "VLC"\n'
            '\tmedia.name = "Active Stream"\n\tpulse.corked = "false"\n'
        )

        with patch.object(self.computer.os, "open_app", return_value=True), \
             patch.object(self.computer.os, "focus_window", return_value=True), \
             patch("subprocess.Popen"), \
             patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=mock_pactl_out)), \
             patch("shutil.which", return_value="/usr/bin/vlc"):
            # 7a. Stream podcast on Spotify
            res_pod = self.agent.run("Play podcast 'AI Daily Brief' on Spotify")
            self.assertTrue(res_pod["success"])
            self.assertTrue(res_pod["audio_verified"])
            self.assertTrue(res_pod["verified_facts"].get("podcast_playing"))

            # 7b. Stream ambient sound on YouTube
            res_amb = self.agent.run("Play ambient rain sound on YouTube")
            self.assertTrue(res_amb["success"])
            self.assertTrue(res_amb["audio_verified"])
            self.assertTrue(res_amb["verified_facts"].get("ambient_playing"))

            # 7c. Play local media player
            res_loc = self.agent.run(f"Play local media {sample_mp3}")
            self.assertTrue(res_loc["success"])
            self.assertTrue(res_loc["audio_verified"])
            self.assertTrue(res_loc["verified_facts"].get("local_media_playing"))


class TestHarnessCrossLearningsUpgrades(unittest.TestCase):
    """Covers improvements synthesized from Agent-S, OSWorld-V2, and daily desktop benchmarks."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(
            scaling_preset="720P",
            enable_scaling=True,
            storage_root=self.tmp_dir.name,
        )
        self.parser = ActionParser(self.computer)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)
        self.inference = InferenceConnector(preferred_engine="simulation")
        self.agent = FridayAgentLoop(
            computer=self.computer,
            inference=self.inference,
            parser=self.parser,
            auditor=self.auditor,
            max_steps=6,
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_agent_proxy_extended_actions_and_guards(self):
        with patch.object(self.computer, "hotkey", return_value={"success": True}) as mock_hk, \
             patch.object(self.computer.mouse, "scroll") as mock_scroll, \
             patch.object(self.computer.mouse, "drag") as mock_drag, \
             patch.object(self.computer, "move", return_value={"success": True}):
            res_hk = self.parser.execute_text("agent.hotkey('ctrl', 's')")
            self.assertTrue(res_hk.success)
            mock_hk.assert_called_once_with("ctrl", "s")

            res_scroll = self.parser.execute_text("agent.scroll(-3)")
            self.assertTrue(res_scroll.success)
            mock_scroll.assert_called_once_with(-3)

            res_drag = self.parser.execute_text("agent.drag(10, 20, 100, 200)")
            self.assertTrue(res_drag.success)
            mock_drag.assert_called_once_with(100, 200, button="left")

        res_empty_open = self.parser.execute_text("agent.open('')")
        self.assertFalse(res_empty_open.success)
        self.assertIsInstance(res_empty_open.output, dict)
        self.assertFalse(res_empty_open.output.get("success"))
        self.assertIn("app_name", res_empty_open.output.get("error", ""))

    def test_extract_code_blocks_prioritizes_actions_over_done(self):
        text = "```python\nagent.click(120, 240)\nagent.done()\n```"
        blocks = self.parser.extract_code_blocks(text)
        self.assertEqual(blocks, ["agent.click(120, 240)"])

    def test_auditor_corked_audio_marks_audio_corked_fact(self):
        mock_pactl_out = """Sink Input #42
\tDriver: PipeWire
\tapplication.name = "Firefox"
\tmedia.name = "Focus Flow"
\tpulse.corked = "true"
"""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=mock_pactl_out)
            rep = self.auditor.verify_audio_playback(expected_query="focus")
            self.assertFalse(rep.passed)
            self.assertTrue((rep.verified_facts or {}).get("corked_only"))
            self.assertTrue((rep.verified_facts or {}).get("audio_corked"))

    def test_os_control_dolphin_tab_reuse_and_clock_alias(self):
        with patch.dict(os.environ, {"FRIDAY_HEADLESS": "0"}), \
             patch.object(self.computer.os, "is_app_running", return_value=True), \
             patch("shutil.which", side_effect=lambda cmd: "/usr/bin/dolphin" if cmd == "dolphin" else None), \
             patch("subprocess.Popen") as mock_popen, \
             patch.object(self.computer.os, "focus_window", return_value=True):
            self.computer.os.system = "Linux"
            ok = self.computer.os.open_folder("/tmp", auto_focus=False)
            self.assertTrue(ok)
            launched_cmd = mock_popen.call_args[0][0]
            self.assertIn("--new-tab", launched_cmd)

        with patch.dict(os.environ, {"FRIDAY_HEADLESS": "0"}), \
             patch("shutil.which", side_effect=lambda cmd: "/usr/bin/kclock" if cmd == "kclock" else None), \
             patch("subprocess.Popen") as mock_popen, \
             patch.object(self.computer.os, "focus_window", return_value=True):
            self.computer.os.system = "Linux"
            ok_clk = self.computer.os.open_app("clock", auto_focus=False)
            self.assertTrue(ok_clk)
            self.assertEqual(mock_popen.call_args[0][0], ["/usr/bin/kclock"])

    def test_run_visual_gui_task_guards_and_recovery(self):
        # Simulates 2B model mistakes recovered via in-step reflection guards:
        # 1) unsupported method agent.search() -> corrected to agent.open('Browser')
        # 2) widget-name typing agent.type('Search Bar') -> corrected to agent.type('weather')
        # 3) CSS selector click -> corrected to element click
        # 4) agent.done() completes cleanly
        replies = iter([
            "```python\nagent.search('weather')\n```",
            "```python\nagent.open('Browser')\n```",
            "```python\nagent.type('Search Bar')\n```",
            "```python\nagent.type('weather forecast', enter=True)\n```",
            "```python\nagent.click(\"button[role='button']\")\n```",
            "```python\nagent.click('[Play First Video Button]')\n```",
            "```python\nagent.done()\n```",
        ])
        seen_windows = ["Desktop"]
        executed_log = []

        def fake_capture():
            return "ZmFrZQ==", seen_windows[-1], 1024, 576

        def fake_execute(action_str: str):
            executed_log.append(action_str)
            if action_str.startswith("agent.open("):
                seen_windows.append("Browser")
                return True, "Opened Browser"
            if "weather forecast" in action_str:
                return True, "Searched weather"
            if "Play First Video Button" in action_str:
                return True, "Playing result"
            return True, "OK"

        res = self.agent.run_visual_gui_task(
            instruction="Open browser and play weather report video",
            max_steps=6,
            capture_fn=fake_capture,
            execute_fn=fake_execute,
            vlm_callable=lambda _msgs: next(replies),
            grounding_mode="element",
        )
        self.assertTrue(res["success"])
        self.assertTrue(res["done"])
        self.assertEqual(len(executed_log), 3)
        self.assertEqual(executed_log[0], "agent.open('Browser')")
        self.assertEqual(executed_log[1], "agent.type('weather forecast', enter=True)")
        self.assertEqual(executed_log[2], "agent.click('[Play First Video Button]')")


if __name__ == "__main__":
    unittest.main()

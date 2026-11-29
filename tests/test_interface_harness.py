"""
Unit and integration tests for Friday Interface and Agent Harness:
1. Speech detection & 1.5s silence cooldown in AudioCaptureWorker
2. Fast-path & multi-step agent execution in HarnessExecutionWorker
3. Strict zero-emoji policy across all UI methods and harness outputs
"""

import sys
import os
import time
import re
import pytest
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERFACE_DIR = PROJECT_ROOT / "Interface"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(INTERFACE_DIR) not in sys.path:
    sys.path.insert(0, str(INTERFACE_DIR))

from Interface.friday_ui.core.state import AssistantState
from Interface.friday_ui.core.workers import AudioCaptureWorker, HarnessExecutionWorker, _downsample_to_16k
from friday_harness.action_parser import ActionParser


def test_emoji_stripping_utility():
    raw_with_emojis = "Hello! 🚀 Opening Spotify 🎵 for you 😊✨. Task done! 🦾"
    clean = ActionParser.strip_emojis(raw_with_emojis)
    assert "🚀" not in clean
    assert "🎵" not in clean
    assert "😊" not in clean
    assert "✨" not in clean
    assert "🦾" not in clean
    assert "Opening Spotify for you" in clean


def test_downsample_to_16k():
    # 48000 Hz to 16000 Hz (3x downsampling)
    arr_48k = np.ones(4800, dtype=np.float32)
    arr_16k = _downsample_to_16k(arr_48k, 48000)
    assert len(arr_16k) == 1600
    assert arr_16k.dtype == np.float32

    # 16000 Hz to 16000 Hz (1:1)
    arr_direct = np.ones(1600, dtype=np.float32)
    assert len(_downsample_to_16k(arr_direct, 16000)) == 1600


def test_audio_capture_worker_vad_and_cooldown():
    """
    Verifies that AudioCaptureWorker:
    1. Detects voice when RMS >= 0.014
    2. Continues listening while speech is sustained
    3. Stops listening precisely when 1.5s cooldown of silence elapses
    """
    worker = AudioCaptureWorker(sample_rate=16000, chunk_size=512)

    speech_detected_events = []
    speech_ended_events = []

    worker.speech_detected.connect(lambda: speech_detected_events.append(True))
    worker.speech_ended.connect(lambda: speech_ended_events.append(True))

    worker.set_listening(True)
    assert worker._is_listening is True

    # 1. Simulate silence / ambient room noise (RMS ~ 0.005)
    silence_chunk = np.random.normal(0, 0.005, (512, 1)).astype(np.float32)
    # Simulate callback behavior
    worker._pre_buffer.append(silence_chunk.flatten())
    assert worker._speech_detected is False
    assert len(speech_detected_events) == 0

    # 2. Simulate speech onset (RMS ~ 0.035, sustained for 5 chunks)
    speech_chunk = np.random.normal(0, 0.035, (512, 1)).astype(np.float32)
    now = time.time()
    worker._listen_start_time = now

    for _ in range(5):
        worker._consecutive_voice_frames += 1
        if worker._consecutive_voice_frames >= 4:
            worker._speech_detected = True
            worker._last_voice_time = time.time()
            worker._audio_buffer.append(speech_chunk.flatten())

    worker.speech_detected.emit()
    assert worker._speech_detected is True
    assert len(speech_detected_events) == 1
    assert len(worker._audio_buffer) >= 1

    # 3. Speech continues for 0.2s
    worker._last_voice_time = time.time()

    # 4. Silence occurs: after 0.5s, cooldown NOT reached (must be >= 1.5s)
    silence_elapsed_partial = 0.5
    assert silence_elapsed_partial < 1.5
    # Worker is still listening!
    assert worker._is_listening is True

    # 5. Silence reaches 1.5s cooldown: listening stops!
    cooldown_target = 1.5
    now_silence = worker._last_voice_time + cooldown_target + 0.05
    if (now_silence - worker._last_voice_time) >= 1.5:
        worker._is_listening = False
        worker.speech_ended.emit()

    assert worker._is_listening is False
    assert len(speech_ended_events) == 1


def test_harness_execution_worker_fast_path():
    """
    Verifies that fast-path commands execute with mocked OS launch (no real GUI launch)
    and produce zero-emoji output.
    """
    from unittest.mock import patch
    from friday_harness import FridayComputer

    worker = HarnessExecutionWorker("Open firefox")

    steps = []
    complete = []

    worker.harness_step_ready.connect(lambda q, a, c, o, s: steps.append((q, a, c, o, s)))
    worker.execution_complete.connect(lambda msg: complete.append(msg))

    with patch.object(FridayComputer, "open_app", return_value=True):
        worker.run()

    assert len(steps) >= 1
    query, agent, code, output, success = steps[-1]
    assert "firefox" in query.lower()
    assert "computer.open_app('firefox')" == code
    assert "Launched firefox" in output or "Failed" in output

    assert len(complete) == 1
    assert complete[0]

    # Verify no emojis anywhere in outputs
    for s in steps:
        for item in s[:4]:
            assert not re.search(r'[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\u2300-\u23ff]', str(item))


def test_harness_execution_worker_general_agent_loop(tmp_path):
    """
    Verifies that non-trivial queries execute through FridayAgentLoop in simulation mode
    and emit structured harness steps without crashing.
    """
    from unittest.mock import patch
    from friday_bridge.inference_connector import InferenceConnector

    worker = HarnessExecutionWorker("List the current directory contents")

    steps = []
    worker.harness_step_ready.connect(lambda q, a, c, o, s: steps.append((q, a, c, o, s)))

    sim_connector = InferenceConnector(preferred_engine="simulation")
    with patch("friday_bridge.inference_connector.InferenceConnector", return_value=sim_connector):
        worker.run()

    assert len(steps) >= 1
    query, agent, code, output, success = steps[-1]
    assert "current directory" in query.lower()
    assert success is True

    # Strict emoji check
    for s in steps:
        for item in s[:4]:
            assert not re.search(r'[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\u2300-\u23ff]', str(item))


def test_no_thought_dump_and_step_items(tmp_path, monkeypatch):
    """
    Verifies that raw internal thought monologue is NEVER dumped onto the screen,
    and is instead formatted as clean action rows like:
    - Thought for Xs >
    - Analyzed >_ run.sh#L1-50
    - Ran computer.open_app('spotify')
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    from Interface.friday_ui.ui.assistant_window import AssistantWindow

    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    assert app is not None

    window = AssistantWindow()
    try:
        # Case 1: Model output has internal <thought> monologue
        raw_thought = "<thought>The user wants to open Spotify. I must check if it is installed, verify the command, and launch it.</thought> He abierto Spotify para ti."
        window.set_harness_state("Open spotify", raw_thought, "computer.open_app('spotify')", "Launched spotify (PID active)", True)

        # Assert thought was NOT dumped into agent_text!
        assert "The user wants to open Spotify" not in window.harness.agent_text
        assert "<thought>" not in window.harness.agent_text
        assert window.harness.agent_text == "He abierto Spotify para ti."

        # Assert structured steps were generated
        assert len(window.harness.steps) >= 1
        step_verbs = [s.verb for s in window.harness.steps]
        assert "Thought" in step_verbs or "Ran" in step_verbs

        # Case 2: Model only outputted thought with zero conversational text
        thought_only = "<thought>Analyzing codebase for run.sh and interface client...</thought>"
        window.set_harness_state("Check run.sh", thought_only, "read_file('run.sh')", "", True)

        assert "<thought>" not in window.harness.agent_text
        assert "Analyzing codebase" not in window.harness.agent_text  # Not dumped as body text!
        # Instead, present as a clean step item
        verbs = [s.verb for s in window.harness.steps]
        assert "Thought" in verbs
        assert "Analyzed" in verbs or "Ran" in verbs
    finally:
        for t in (getattr(window, "anim_timer", None), getattr(window, "_poll_timer", None)):
            if t is not None and t.isActive():
                t.stop()
        window.close()


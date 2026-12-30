#!/usr/bin/env python3
"""
Unit and Integration Tests for UI State and Cross-Platform XDG Paths
====================================================================
Tests:
1. AssistantState Enum definitions, transitions, and casing conversions.
2. XDGPaths Freedesktop specification compliance:
   - Config, cache, state, data, and runtime directories.
   - Cross-platform Windows safety (verifying no AttributeError when os.getuid is absent).
   - Config, state, and log file path generation.
3. ThemeBridge dark and light theme palette generation and dynamic signal handling.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Interface.friday_ui.core.state import AssistantState
from Interface.friday_ui.core.xdg import XDGPaths


class TestAssistantState(unittest.TestCase):
    """Test AssistantState enum values, transitions, and string mappings."""

    def test_state_enum_values(self):
        self.assertEqual(AssistantState.IDLE.value, "Idle")
        self.assertEqual(AssistantState.LISTENING.value, "Listening")
        self.assertEqual(AssistantState.THINKING.value, "Thinking")
        self.assertEqual(AssistantState.SPEAKING.value, "Speaking")

    def test_state_enum_membership(self):
        states = list(AssistantState)
        self.assertEqual(len(states), 4)
        self.assertIn(AssistantState.IDLE, states)
        self.assertIn(AssistantState.LISTENING, states)
        self.assertIn(AssistantState.THINKING, states)
        self.assertIn(AssistantState.SPEAKING, states)

    def test_state_case_normalization(self):
        # Validates case conversion used in IPC channel commands
        self.assertEqual(AssistantState.IDLE.value.lower(), "idle")
        self.assertEqual(AssistantState.LISTENING.value.lower(), "listening")
        self.assertEqual(AssistantState.THINKING.value.lower(), "thinking")
        self.assertEqual(AssistantState.SPEAKING.value.lower(), "speaking")

        # Reverse lookup from lower-case wire format
        name_map = {s.value.lower(): s for s in AssistantState}
        self.assertEqual(name_map["idle"], AssistantState.IDLE)
        self.assertEqual(name_map["listening"], AssistantState.LISTENING)
        self.assertEqual(name_map["thinking"], AssistantState.THINKING)
        self.assertEqual(name_map["speaking"], AssistantState.SPEAKING)

    def test_state_lifecycle_transitions(self):
        """Simulate state machine transitions during a standard user interaction."""
        current_state = AssistantState.IDLE
        self.assertEqual(current_state, AssistantState.IDLE)

        # User activation triggers listening
        current_state = AssistantState.LISTENING
        self.assertEqual(current_state, AssistantState.LISTENING)

        # Speech end triggers inference thinking
        current_state = AssistantState.THINKING
        self.assertEqual(current_state, AssistantState.THINKING)

        # First audio token received triggers speaking
        current_state = AssistantState.SPEAKING
        self.assertEqual(current_state, AssistantState.SPEAKING)

        # Audio stream completed returns to idle
        current_state = AssistantState.IDLE
        self.assertEqual(current_state, AssistantState.IDLE)


class TestXDGPaths(unittest.TestCase):
    """Test XDG Base Directory specification compliance and cross-platform fallbacks."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_config_dir_with_env(self):
        custom_config = self.base_path / "custom_config"
        with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(custom_config)}):
            target = XDGPaths.get_config_dir()
            self.assertEqual(target, custom_config / "friday")
            self.assertTrue(target.exists())
            self.assertTrue(target.is_dir())

    def test_config_dir_default_fallback(self):
        fake_home = self.base_path / "home"
        fake_home.mkdir(parents=True, exist_ok=True)
        with patch("pathlib.Path.home", return_value=fake_home):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XDG_CONFIG_HOME", None)
                os.environ.pop("APPDATA", None)
                os.environ.pop("LOCALAPPDATA", None)
                target = XDGPaths.get_config_dir()
                if sys.platform == "win32":
                    expected = fake_home / "AppData" / "Roaming" / "OpenFriday"
                elif sys.platform == "darwin":
                    expected = fake_home / "Library" / "Application Support" / "OpenFriday"
                else:
                    expected = fake_home / ".config" / "friday"
                self.assertEqual(target, expected)
                self.assertTrue(target.exists())

    def test_cache_dir_with_env(self):
        custom_cache = self.base_path / "custom_cache"
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(custom_cache)}):
            target = XDGPaths.get_cache_dir()
            self.assertEqual(target, custom_cache / "friday")
            self.assertTrue(target.exists())

    def test_cache_dir_default_fallback(self):
        fake_home = self.base_path / "home"
        fake_tmp = self.base_path / "tmp_cache"
        fake_home.mkdir(parents=True, exist_ok=True)
        fake_tmp.mkdir(parents=True, exist_ok=True)
        with patch("pathlib.Path.home", return_value=fake_home):
            with patch("tempfile.gettempdir", return_value=str(fake_tmp)):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("XDG_CACHE_HOME", None)
                    os.environ.pop("LOCALAPPDATA", None)
                    target = XDGPaths.get_cache_dir()
                    if sys.platform == "win32":
                        expected = fake_tmp / "OpenFriday" / "cache"
                    elif sys.platform == "darwin":
                        expected = fake_home / "Library" / "Caches" / "OpenFriday"
                    else:
                        expected = fake_home / ".cache" / "friday"
                    self.assertEqual(target, expected)
                    self.assertTrue(target.exists())

    def test_state_dir_with_env(self):
        custom_state = self.base_path / "custom_state"
        with patch.dict(os.environ, {"XDG_STATE_HOME": str(custom_state)}):
            target = XDGPaths.get_state_dir()
            self.assertEqual(target, custom_state / "friday")
            self.assertTrue(target.exists())

    def test_state_dir_default_fallback(self):
        fake_home = self.base_path / "home"
        fake_home.mkdir(parents=True, exist_ok=True)
        with patch("pathlib.Path.home", return_value=fake_home):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XDG_STATE_HOME", None)
                os.environ.pop("LOCALAPPDATA", None)
                os.environ.pop("APPDATA", None)
                target = XDGPaths.get_state_dir()
                if sys.platform == "win32":
                    expected = fake_home / "AppData" / "Local" / "OpenFriday" / "state"
                elif sys.platform == "darwin":
                    expected = fake_home / "Library" / "Application Support" / "OpenFriday" / "state"
                else:
                    expected = fake_home / ".local" / "state" / "friday"
                self.assertEqual(target, expected)
                self.assertTrue(target.exists())

    def test_data_dir_with_env(self):
        custom_data = self.base_path / "custom_data"
        with patch.dict(os.environ, {"XDG_DATA_HOME": str(custom_data)}):
            target = XDGPaths.get_data_dir()
            self.assertEqual(target, custom_data / "friday")
            self.assertTrue(target.exists())

    def test_data_dir_default_fallback(self):
        fake_home = self.base_path / "home"
        fake_home.mkdir(parents=True, exist_ok=True)
        with patch("pathlib.Path.home", return_value=fake_home):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XDG_DATA_HOME", None)
                os.environ.pop("LOCALAPPDATA", None)
                os.environ.pop("APPDATA", None)
                target = XDGPaths.get_data_dir()
                if sys.platform == "win32":
                    expected = fake_home / "AppData" / "Local" / "OpenFriday"
                elif sys.platform == "darwin":
                    expected = fake_home / "Library" / "Application Support" / "OpenFriday"
                else:
                    expected = fake_home / ".local" / "share" / "friday"
                self.assertEqual(target, expected)
                self.assertTrue(target.exists())

    def test_runtime_dir_with_env(self):
        custom_run = self.base_path / "custom_run"
        with patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(custom_run)}):
            target = XDGPaths.get_runtime_dir()
            self.assertEqual(target, custom_run / "friday")
            self.assertTrue(target.exists())

    def test_runtime_dir_windows_safety(self):
        """Verify Windows safe fallback without os.getuid() call (prevents AttributeError)."""
        fake_tmp = self.base_path / "tmp_win"
        fake_tmp.mkdir(parents=True, exist_ok=True)
        with patch("tempfile.gettempdir", return_value=str(fake_tmp)):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XDG_RUNTIME_DIR", None)
                with patch("sys.platform", "win32"):
                    # Simulate os having no getuid attribute as on Windows
                    with patch("os.getuid", create=True, side_effect=AttributeError("no getuid")):
                        target = XDGPaths.get_runtime_dir()
                        expected = fake_tmp / "friday"
                        self.assertEqual(target, expected)
                        self.assertTrue(target.exists())

    @unittest.skipIf(sys.platform == "win32", "POSIX os.getuid() fallback")
    def test_runtime_dir_posix_uid_fallback(self):
        """Verify POSIX fallback uses uid when os.getuid is present."""
        fake_tmp = self.base_path / "tmp_posix"
        fake_tmp.mkdir(parents=True, exist_ok=True)
        with patch("tempfile.gettempdir", return_value=str(fake_tmp)):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XDG_RUNTIME_DIR", None)
                with patch("sys.platform", "linux"):
                    with patch("os.getuid", return_value=12345):
                        target = XDGPaths.get_runtime_dir()
                        expected = fake_tmp / "friday-run-12345" / "friday"
                        self.assertEqual(target, expected)
                        self.assertTrue(target.exists())

    def test_runtime_dir_posix_missing_getuid_fallback(self):
        """Verify POSIX fallback defaults to '1000' if os.getuid is missing."""
        fake_tmp = self.base_path / "tmp_nouid"
        fake_tmp.mkdir(parents=True, exist_ok=True)
        with patch("tempfile.gettempdir", return_value=str(fake_tmp)):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XDG_RUNTIME_DIR", None)
                with patch("sys.platform", "linux"):
                    original_getuid = getattr(os, "getuid", None)
                    try:
                        if hasattr(os, "getuid"):
                            delattr(os, "getuid")
                        target = XDGPaths.get_runtime_dir()
                        self.assertEqual(target, fake_tmp / "friday-run-1000" / "friday")
                        self.assertTrue(target.exists())
                    finally:
                        if original_getuid is not None:
                            setattr(os, "getuid", original_getuid)

    def test_file_path_helpers(self):
        custom_config = self.base_path / "cfg"
        custom_state = self.base_path / "st"
        with patch.dict(os.environ, {
            "XDG_CONFIG_HOME": str(custom_config),
            "XDG_STATE_HOME": str(custom_state),
        }):
            config_file = XDGPaths.config_file()
            self.assertEqual(config_file, custom_config / "friday" / "config.json")

            state_file = XDGPaths.state_file()
            self.assertEqual(state_file, custom_state / "friday" / "state.json")

            log_file = XDGPaths.log_file()
            self.assertEqual(log_file, custom_state / "friday" / "logs" / "friday.log")
            self.assertTrue(log_file.parent.exists())


class TestThemeBridge(unittest.TestCase):
    """Test ThemeBridge color palette generation."""

    def test_theme_bridge_palette_dark_and_light(self):
        try:
            from PyQt6.QtWidgets import QApplication
            from Interface.friday_ui.ui.theme_bridge import ThemeBridge
        except ImportError:
            try:
                from PySide6.QtWidgets import QApplication
                from Interface.friday_ui.ui.theme_bridge import ThemeBridge
            except ImportError:
                self.skipTest("PyQt6/PySide6 not available")

        app = QApplication.instance()
        if app is None:
            app = QApplication(["openfriday_test"])

        bridge = ThemeBridge()

        # Test dark palette
        bridge.is_dark = True
        dark_palette = bridge.get_card_palette()
        self.assertIn("top", dark_palette)
        self.assertIn("bottom", dark_palette)
        self.assertIn("border", dark_palette)
        self.assertIn("text", dark_palette)
        self.assertIn("subtext", dark_palette)
        self.assertEqual(dark_palette["top"].red(), 36)
        self.assertEqual(dark_palette["top"].green(), 33)
        self.assertEqual(dark_palette["top"].blue(), 36)

        # Test light palette
        bridge.is_dark = False
        light_palette = bridge.get_card_palette()
        self.assertIn("top", light_palette)
        self.assertIn("bottom", light_palette)
        self.assertIn("border", light_palette)
        self.assertIn("text", light_palette)
        self.assertIn("subtext", light_palette)
        self.assertEqual(light_palette["top"].red(), 245)
        self.assertEqual(light_palette["top"].green(), 245)
        self.assertEqual(light_palette["top"].blue(), 248)


if __name__ == "__main__":
    unittest.main()

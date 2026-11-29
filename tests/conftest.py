"""
Pytest Global Configuration and Headless Qt Fixture for OpenFriday
==================================================================
Ensures headless offscreen Qt platform execution and project path setup.
"""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Enforce offscreen Qt rendering and headless OS automation across all test runs
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("FRIDAY_HEADLESS", "1")

# Guard against mouseinfo sys.exit when tkinter is not installed on Linux
if "mouseinfo" not in sys.modules:
    sys.modules["mouseinfo"] = MagicMock()

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

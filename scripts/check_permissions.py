#!/usr/bin/env python3
"""
OpenFriday — Cross-Platform Permission Doctor CLI
=================================================
Thin stdlib-only CLI entrypoint delegating to `friday_harness/os_permissions.py`
so installers, CI, standalone copies, and the GUI all share one single source
of truth.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import List, Optional


def _load_engine():
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir.parent / "friday_harness" / "os_permissions.py",
        script_dir / "os_permissions.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("openfriday_os_permissions", path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                return mod
    raise RuntimeError(
        "Could not locate friday_harness/os_permissions.py. "
        "Reinstall OpenFriday or run 'Friday --check-permissions'."
    )


_engine = _load_engine()
PermissionCheck = _engine.PermissionCheck
check_linux_permissions = _engine.check_linux_permissions
check_windows_permissions = _engine.check_windows_permissions
check_macos_permissions = _engine.check_macos_permissions
run_permission_checks = _engine.run_permission_checks
open_settings_uris = _engine.open_settings_uris


def main(argv: Optional[List[str]] = None) -> int:
    return int(_engine.main(argv))


if __name__ == "__main__":
    sys.exit(main())

"""
Static Entrypoint-Reachability Guardrail (Phase 0 / Phase 7)
============================================================
Walks static Python AST imports starting from `Interface/interface.py` and
verifies that every wired v0.3/v0.4 runtime module is reachable from the
production desktop entrypoint — preventing a second "dormant module" regression.
"""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path
from typing import Dict, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERFACE_ROOT = PROJECT_ROOT / "Interface"

REQUIRED_WIRED_MODULES = (
    "friday_harness.runtime.service",
    "friday_harness.runtime.runtime",
    "friday_harness.runtime.context",
    "friday_harness.runtime.tools",
    "friday_harness.runtime.turns",
    "friday_harness.runtime.perception_service",
    "friday_harness.runtime.events",
    "friday_harness.runtime.state",
    "friday_harness.runtime.scheduler",
    "friday_harness.runtime.policy",
    "friday_harness.runtime.memory",
    "friday_harness.knowledge_tools",
    "friday_harness.mcp_client",
    "friday_harness.perception",
    "friday_harness.sandbox",
    "friday_harness.telemetry",
    "friday_harness.updater",
    "friday_bridge.omni_adapter",
    "friday_bridge.audio_pipeline",
    "friday_bridge.audio_service",
    "friday_ui.core.runtime_bridge",
)


def _module_to_path(mod_name: str) -> Path | None:
    parts = mod_name.split(".")
    for root in (PROJECT_ROOT, INTERFACE_ROOT):
        cand_file = root.joinpath(*parts).with_suffix(".py")
        if cand_file.is_file():
            return cand_file
        cand_pkg = root.joinpath(*parts) / "__init__.py"
        if cand_pkg.is_file():
            return cand_pkg
    return None


def _extract_imports(file_path: Path, current_module: str) -> Set[str]:
    source = file_path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source, filename=str(file_path))
    imports: Set[str] = set()
    is_pkg = file_path.name == "__init__.py"
    pkg_parts = current_module.split(".") if is_pkg else current_module.split(".")[:-1]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                if node.module:
                    target = ".".join(base + node.module.split("."))
                else:
                    target = ".".join(base)
            else:
                target = node.module or ""
            if target:
                imports.add(target)
                for alias in node.names:
                    if alias.name != "*":
                        imports.add(f"{target}.{alias.name}")
    return imports


def _collect_reachable(entry_file: Path, entry_module: str) -> Set[str]:
    visited: Set[str] = set()
    queue: deque[tuple[str, Path]] = deque([(entry_module, entry_file)])

    while queue:
        mod_name, mod_path = queue.popleft()
        if mod_name in visited:
            continue
        visited.add(mod_name)
        for imp in _extract_imports(mod_path, mod_name):
            if imp in visited:
                continue
            resolved = _module_to_path(imp)
            if resolved is not None:
                queue.append((imp, resolved))
    return visited


def test_all_v04_runtime_modules_are_reachable_from_interface_entrypoint():
    entry = INTERFACE_ROOT / "interface.py"
    assert entry.is_file()
    reachable = _collect_reachable(entry, "interface")
    missing = [mod for mod in REQUIRED_WIRED_MODULES if mod not in reachable]
    assert not missing, f"Dormant/unreachable runtime modules from Interface/interface.py: {missing}"


def test_episodic_memory_remains_deleted():
    assert not (PROJECT_ROOT / "friday_harness" / "episodic_memory.py").exists()

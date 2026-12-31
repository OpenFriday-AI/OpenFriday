#!/usr/bin/env python3
"""Deterministic AST, boundary, cross-platform, and doc-freshness linter for OpenFriday."""

from __future__ import annotations

import ast
import json
import re
import sys
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[1]

SCAN_DIRS: tuple[str, ...] = (
    "friday_harness",
    "friday_bridge",
    "Interface/friday_ui",
    "scripts",
)

FORBIDDEN_COMMENT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "COMMENT_WORKAROUND",
        re.compile(r"#\s*(?:HACK|XXX|WORKAROUND|FIXME\s+hack|TODO\s+retry|sleep\s+because)\b", re.IGNORECASE),
        "Remove workaround/apology comment; fix the root cause or encode the invariant in a lint rule or test.",
    ),
    (
        "BARE_NOQA",
        re.compile(r"#\s*noqa\s*(?:$|\s+#)", re.IGNORECASE),
        "Never use bare `# noqa`. Specify an explicit rule code (e.g. `# noqa: E402`) or fix the lint error.",
    ),
    (
        "BARE_TYPE_IGNORE",
        re.compile(r"#\s*type:\s*ignore\s*$", re.IGNORECASE),
        "Never use bare `# type: ignore`. Specify the exact error code (e.g. `# type: ignore[assignment]`) or fix the type.",
    ),
)

INTERFACE_FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "friday_harness.runtime.live_loop",
    "friday_harness.runtime.turns",
    "friday_bridge.inference_connector",
    "lfm3_inference_engines",
)

LIVE_LOOP_FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "friday_harness.runtime.turns",
    "friday_harness.mcp_client",
)

LIVE_LOOP_FORBIDDEN_NAMES: tuple[str, ...] = (
    "ContextBuilder",
    "TurnRunner",
    "MCPManager",
)

CORE_FORBIDDEN_UI_PREFIXES: tuple[str, ...] = (
    "Interface",
    "friday_ui",
    "PyQt6",
    "PySide6",
)

STRICT_NO_INLINE_COMMENT_FILES: frozenset[str] = frozenset(
    {
        "friday_harness/runtime/docked_plan.py",
        "scripts/verify.py",
    }
)

ALLOWED_STRICT_COMMENT_RE = re.compile(
    r"^#(?:!|\s*(?:noqa:\s*[A-Z0-9,\s]+|type:\s*ignore\[[^\]]+\]|(?:INVARIANT|PROTOCOL|DSP|SAFETY):))",
)

RAW_BACKSLASH_PATH_FSTRING_RE = re.compile(r"""(?:path|file|dir|src|dst)\s*=\s*["']$""", re.IGNORECASE)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str
    fix: str


def _iter_python_files(root: Path, dirs: Sequence[str]) -> Iterable[Path]:
    for rel in dirs:
        base = root / rel
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if any(part in {"__pycache__", ".venv", "test_venv", "bin"} for part in path.parts):
                continue
            yield path


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _check_comments(root: Path, path: Path) -> List[Violation]:
    rel = _rel(root, path)
    if rel == "scripts/lint_guardrails.py":
        return []
    violations: List[Violation] = []
    try:
        with path.open("rb") as fh:
            for tok in tokenize.tokenize(fh.readline):
                if tok.type != tokenize.COMMENT:
                    continue
                for rule, pat, fix in FORBIDDEN_COMMENT_PATTERNS:
                    if pat.search(tok.string):
                        violations.append(
                            Violation(
                                rule=rule,
                                path=rel,
                                line=tok.start[0],
                                message=f"Disallowed comment: {tok.string.strip()}",
                                fix=fix,
                            )
                        )
                if rel in STRICT_NO_INLINE_COMMENT_FILES and not ALLOWED_STRICT_COMMENT_RE.match(tok.string.strip()):
                    violations.append(
                        Violation(
                            rule="STRICT_INLINE_COMMENT_BAN",
                            path=rel,
                            line=tok.start[0],
                            message=f"Disallowed inline comment in strict module: {tok.string.strip()}",
                            fix="Delete explanatory comments (99% comment ban); use clear names, docstrings, or tagged `# INVARIANT:` / `# PROTOCOL:` / `# DSP:` notes only.",
                        )
                    )
    except (tokenize.TokenError, OSError, SyntaxError):
        return violations
    return violations


def _imported_modules(node: ast.AST) -> List[tuple[str, List[str]]]:
    if isinstance(node, ast.Import):
        return [(alias.name, []) for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        return [(mod, [alias.name for alias in node.names])]
    return []


def _check_ast(root: Path, path: Path) -> List[Violation]:
    rel = _rel(root, path)
    if rel == "scripts/lint_guardrails.py":
        return []
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
    except (OSError, SyntaxError) as exc:
        return [
            Violation(
                rule="SYNTAX_ERROR",
                path=rel,
                line=getattr(exc, "lineno", 1) or 1,
                message=f"Failed to parse Python file: {exc}",
                fix="Fix syntax error before running guardrails.",
            )
        ]

    violations: List[Violation] = []
    is_interface = rel.startswith("Interface/")
    is_live_loop = rel == "friday_harness/runtime/live_loop.py"
    is_harness = rel.startswith("friday_harness/")
    is_core_non_ui = rel.startswith(("friday_harness/", "friday_bridge/"))

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            violations.append(
                Violation(
                    rule="BARE_EXCEPT",
                    path=rel,
                    line=node.lineno,
                    message="Bare `except:` swallows KeyboardInterrupt and SystemExit.",
                    fix="Catch a specific exception type (e.g. `except OSError:`) instead of bare `except:`.",
                )
            )

        if isinstance(node, ast.AsyncFunctionDef):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "sleep"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "time"
                ):
                    violations.append(
                        Violation(
                            rule="ASYNC_BLOCKING_SLEEP",
                            path=rel,
                            line=sub.lineno,
                            message="Blocking `time.sleep()` called inside `async def`.",
                            fix="Replace `time.sleep(...)` with `await asyncio.sleep(...)` so the event loop stays non-blocking.",
                        )
                    )

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for mod, names in _imported_modules(node):
                if is_core_non_ui:
                    for prefix in CORE_FORBIDDEN_UI_PREFIXES:
                        if mod == prefix or mod.startswith(prefix + "."):
                            violations.append(
                                Violation(
                                    rule="BOUNDARY_CORE_NO_UI",
                                    path=rel,
                                    line=node.lineno,
                                    message=f"Core module imports UI/Qt package '{mod}'.",
                                    fix="Keep friday_harness/ and friday_bridge/ strictly UI-agnostic; emit runtime events instead of importing Qt/Interface.",
                                )
                            )
                if is_interface:
                    for forbidden in INTERFACE_FORBIDDEN_IMPORTS:
                        if mod == forbidden or mod.startswith(forbidden + "."):
                            violations.append(
                                Violation(
                                    rule="BOUNDARY_UI_IMPORT",
                                    path=rel,
                                    line=node.lineno,
                                    message=f"UI module imports restricted runtime/inference module '{mod}'.",
                                    fix="Route UI calls through FridayRuntimeService / RuntimeBridge signals instead of importing harness/inference internals.",
                                )
                            )
                if is_live_loop:
                    for forbidden in LIVE_LOOP_FORBIDDEN_IMPORTS:
                        if mod == forbidden or mod.startswith(forbidden + "."):
                            allowed = {"TurnRunResult", "TurnStepRecord"}
                            if mod == "friday_harness.runtime.turns" and names and set(names).issubset(allowed):
                                continue
                            violations.append(
                                Violation(
                                    rule="BOUNDARY_FRIDAY_MODE_ISOLATION",
                                    path=rel,
                                    line=node.lineno,
                                    message=f"Friday Mode live_loop.py imports Docked/MCP module '{mod}'.",
                                    fix="Keep Friday Mode isolated from Docked context/MCP; use the async delegate_docked callback/event bridge.",
                                )
                            )
                    for name in names:
                        if name in LIVE_LOOP_FORBIDDEN_NAMES:
                            violations.append(
                                Violation(
                                    rule="BOUNDARY_FRIDAY_MODE_ISOLATION",
                                    path=rel,
                                    line=node.lineno,
                                    message=f"Friday Mode live_loop.py imports Docked symbol '{name}'.",
                                    fix="Use LiveMotorContextBuilder in live_loop.py and delegate Docked work via delegate_docked.",
                                )
                            )

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "/dev/null":
                violations.append(
                    Violation(
                        rule="PORTABLE_DEVNULL",
                        path=rel,
                        line=node.lineno,
                        message="Hardcoded POSIX '/dev/null' path literal.",
                        fix="Replace '/dev/null' with `os.devnull` or `subprocess.DEVNULL` for Windows compatibility.",
                    )
                )

        if isinstance(node, ast.Call):
            func = node.func
            func_name = ""
            if isinstance(func, ast.Attribute):
                func_name = func.attr
            elif isinstance(func, ast.Name):
                func_name = func.id

            if func_name in {"run", "Popen", "check_output", "check_call", "call"} and node.args:
                first_arg = node.args[0]
                if isinstance(first_arg, (ast.List, ast.Tuple)) and first_arg.elts:
                    cmd0 = first_arg.elts[0]
                    if isinstance(cmd0, ast.Constant) and cmd0.value == "python3":
                        violations.append(
                            Violation(
                                rule="PORTABLE_PYTHON_EXE",
                                path=rel,
                                line=node.lineno,
                                message="Hardcoded 'python3' executable in subprocess command.",
                                fix="Replace 'python3' with `sys.executable` so venv and Windows runners resolve correctly.",
                            )
                        )

            if is_harness and func_name == "Popen" and rel not in {"friday_harness/os_control.py", "friday_harness/terminal.py", "friday_harness/display.py", "friday_harness/mcp_client.py"}:
                if not any(
                    isinstance(n, ast.Attribute) and n.attr == "is_headless"
                    for n in ast.walk(tree)
                ) and "FRIDAY_HEADLESS" not in source:
                    violations.append(
                        Violation(
                            rule="HEADLESS_GUARD_POPEN",
                            path=rel,
                            line=node.lineno,
                            message="subprocess.Popen called in friday_harness without a FRIDAY_HEADLESS / is_headless guard.",
                            fix="Check `os.environ.get('FRIDAY_HEADLESS') == '1'` or `OsController.is_headless()` before spawning subprocesses.",
                        )
                    )

        if isinstance(node, ast.JoinedStr):
            for idx, part in enumerate(node.values[:-1]):
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    if RAW_BACKSLASH_PATH_FSTRING_RE.search(part.value):
                        nxt = node.values[idx + 1]
                        if isinstance(nxt, ast.FormattedValue) and nxt.conversion == -1:
                            inner = ast.unparse(nxt.value) if hasattr(ast, "unparse") else ""
                            if "json.dumps" not in inner and "as_posix" not in inner:
                                violations.append(
                                    Violation(
                                        rule="WINDOWS_BACKSLASH_FSTRING",
                                        path=rel,
                                        line=node.lineno,
                                        message=f"Raw path interpolation inside quoted f-string near '{part.value[-20:]}'.",
                                        fix="Serialize paths with `json.dumps(path)` or `Path(path).as_posix()` to avoid Windows backslash escapes.",
                                    )
                                )

    return violations


def _expand_brace_path(spec: str) -> List[str]:
    match = re.search(r"\{([^{}]+)\}", spec)
    if not match:
        return [spec]
    prefix = spec[: match.start()]
    suffix = spec[match.end() :]
    out: List[str] = []
    for item in match.group(1).split(","):
        out.extend(_expand_brace_path(f"{prefix}{item.strip()}{suffix}"))
    return out


def _check_feature_map(root: Path) -> List[Violation]:
    fmap = root / "docs" / "FEATURE_MAP.md"
    if not fmap.exists():
        return [
            Violation(
                rule="FEATURE_MAP_MISSING",
                path="docs/FEATURE_MAP.md",
                line=1,
                message="docs/FEATURE_MAP.md is missing.",
                fix="Create docs/FEATURE_MAP.md mapping every feature module to its paths, state models, and verify command.",
            )
        ]
    text = fmap.read_text(encoding="utf-8")
    violations: List[Violation] = []
    check_dirs = (
        ("friday_harness", root / "friday_harness"),
        ("friday_harness/runtime", root / "friday_harness" / "runtime"),
        ("friday_bridge", root / "friday_bridge"),
        ("Interface/friday_ui/ui", root / "Interface" / "friday_ui" / "ui"),
    )
    for label, directory in check_dirs:
        if not directory.exists():
            continue
        for py in sorted(directory.glob("*.py")):
            if py.name == "__init__.py":
                continue
            stem = py.stem
            if stem not in text:
                violations.append(
                    Violation(
                        rule="FEATURE_MAP_STALE",
                        path="docs/FEATURE_MAP.md",
                        line=1,
                        message=f"Module '{label}/{py.name}' is not indexed in docs/FEATURE_MAP.md.",
                        fix=f"Add `{stem}` under the matching subsystem row in docs/FEATURE_MAP.md.",
                    )
                )
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip().startswith("|") or line.strip().startswith("| :---") or "| Code Paths |" in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 2:
            continue
        for raw_token in re.findall(r"`([^`]+)`", cols[1]):
            for expanded in _expand_brace_path(raw_token):
                cleaned = expanded.rstrip("/")
                if "*" in cleaned:
                    if not any(root.glob(cleaned)):
                        violations.append(
                            Violation(
                                rule="FEATURE_MAP_PHANTOM_PATH",
                                path="docs/FEATURE_MAP.md",
                                line=lineno,
                                message=f"Listed path glob '{expanded}' matches no files on disk.",
                                fix="Update or remove nonexistent paths in docs/FEATURE_MAP.md.",
                            )
                        )
                elif not (root / cleaned).exists():
                    violations.append(
                        Violation(
                            rule="FEATURE_MAP_PHANTOM_PATH",
                            path="docs/FEATURE_MAP.md",
                            line=lineno,
                            message=f"Listed path '{expanded}' does not exist on disk.",
                            fix=f"Remove or fix '{expanded}' in docs/FEATURE_MAP.md so every indexed path is real.",
                        )
                    )
    return violations


def _check_markdown_links(root: Path) -> List[Violation]:
    skip_dirs = {".git", ".venv", "test_venv", "node_modules", "target", ".pytest_cache", "models", "data"}
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    has_parent_workspace = (root.parent / "ARCHITECTURE.md").exists()
    violations: List[Violation] = []
    for md in sorted(root.rglob("*.md")):
        if any(part in skip_dirs for part in md.parts):
            continue
        rel = _rel(root, md)
        for lineno, line in enumerate(md.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            for match in link_re.finditer(line):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_path = target.split("#", 1)[0].strip()
                if not target_path:
                    continue
                if target_path.startswith("../") and not has_parent_workspace:
                    continue
                if not (md.parent / target_path).resolve().exists():
                    violations.append(
                        Violation(
                            rule="BROKEN_DOC_LINK",
                            path=rel,
                            line=lineno,
                            message=f"Broken relative markdown link '{target}'.",
                            fix=f"Fix or remove broken link '{target}' in {rel}.",
                        )
                    )
    return violations


def run_guardrails(root: Path = ROOT) -> List[Violation]:
    violations: List[Violation] = []
    for path in _iter_python_files(root, SCAN_DIRS):
        violations.extend(_check_ast(root, path))
        violations.extend(_check_comments(root, path))
    violations.extend(_check_feature_map(root))
    violations.extend(_check_markdown_links(root))
    return violations


def main() -> int:
    as_json = "--json" in sys.argv[1:]
    violations = run_guardrails(ROOT)
    if as_json:
        print(
            json.dumps(
                {
                    "ok": len(violations) == 0,
                    "count": len(violations),
                    "violations": [asdict(v) for v in violations],
                },
                indent=2,
            )
        )
    else:
        for v in violations:
            print(f"[{v.rule}] {v.path}:{v.line}: {v.message}\n  FIX: {v.fix}")
        print(f"lint_guardrails: {'PASS' if not violations else 'FAIL'} ({len(violations)} violation(s))")
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())

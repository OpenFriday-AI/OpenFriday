# AGENTS.md — Development Guidelines

## Mission
Build a delightful, responsive, and private desktop AI assistant that follows the user's design vision and delivers an exceptional user experience.

---

## 1. Follow User Design & Experience
- **User-Centric Design:** Prioritize the user's aesthetic preferences, UI layouts, and interaction flows.
- **Polished Feel:** Maintain smooth visual feedback, clean theming, and an intuitive, unobtrusive presence on the desktop.
- **Intentional Iteration:** Listen closely to user feedback and adapt implementations to match their intended look and behavior.

---

## 2. Engineering Best Practices
- **Smooth & Responsive UI:** Keep the main interface responsive. Always offload heavy operations (model inference, audio capture, long I/O) to background workers.
- **Clean & Readable Code:** Write modular, well-structured, and maintainable code with clear naming and sensible types.
- **Solid Architecture:** Keep UI, bridge/service layers, and inference engines decoupled so components can be tested and enhanced independently.
- **Safe Development:**
  - Avoid destructive filesystem or git operations.
  - Respect existing user settings and configurations.
  - Keep large binary weights and cache artifacts out of version control.
- **Reliable Verification:** Validate changes with quick builds, syntax checks, or tests to ensure a stable, regression-free assistant.

---

## 2.5 Skydive Dual-Mode Architecture Invariants (`LFM3-Omni-2B`)
OpenFriday runs a single local **2B multimodal model (`LFM3-Omni-2B`)** with **no external TTS model**. Preserve these architectural boundaries:
- **Shared System 0 (Always On · 0 LLM Tokens):** `FridayRuntimeService` shares deterministic reflexes across both modes (`EventBus`, `WorldState`, `PolicyBroker` + `GuiLease`, `AudioService`, `PerceptionService`, `MemoryCore`). Never push deterministic plumbing (VAD, barge-in, frame-diffing, manual mouse takeover) onto the 2B model.
- **Strictly Isolated Model Contexts:**
  - **Friday Mode (`friday_mode`, Detached Skydive-Style):** Uses `LiveMotorContextBuilder` + `LiveActionLoop` (`friday_harness/runtime/live_loop.py`). Entering `friday_mode` always starts a **fresh rolling stream context** (never inherits Docked chat history or backend/MCP schemas). Captures and binds a fresh desktop screenshot on every tick via `PerceptionService` (routed to `llama-server` `/v1/chat/completions` with `image_url` + `reasoning_budget=0` + `enable_thinking=False` because libmtmd's `/completion` endpoint ignores legacy `image_data`), preserves the user's goal across multi-step ticks, and grants per-task local motor scope (`grant_local_task_scope`) for explicit user-initiated turns (revoked in `finally`). Exposes **7 pure desktop tools only** (`ToolRegistry(profile="friday_mode")`: `click` with `button`/`clicks`, `drag`, `scroll`, `type_text`, `press_key` with `+` combos, `highlight`, `wait`). Enforces zero `<think>` via GBNF `root ::= (tool-call | plain-text)`: `<tool_call>` executes immediately; any `plain-text` reply is routed by **Settings → Friday Mode** (`Voice` = native 24 kHz `LiquidCodec` Omni audio; `Text Bubbles` = anchored dark OLED bubbles). **Never inject `output_mode` into the model's prompt** and **do not add a pill toggle** that flips the audio head mid-session.
  - **Docked Mode (`docked`, Right-Edge Sidebar):** Uses `ContextBuilder` + `TurnRunner` with a persistent 32K agent context, `<think>` enabled, Core-24 (`ToolRegistry(profile="core")`) + Knowledge-4 + MCP (`mcp__*`) + orchestration.
- **Training Contract Parity:** Keep `ToolRegistry(profile="core" | "friday_mode")`, `DOCKED_MODE_SYSTEM_PROMPT`, and `FRIDAY_MODE_SYSTEM_PROMPT` synced with `../friday-loop-train/scripts/data/v3_harness_contract.py`.
- **Normalized GUI Coordinates (`0–1000`):** All model-facing GUI coordinate parameters (`click`, `double_click`, `right_click`, `drag` `to_x`/`to_y`, and `highlight`) use resolution-invariant `0–1000` normalized coordinates (`(0,0)` top-left, `(1000,1000)` bottom-right). System 0 deterministically maps them to physical screen pixels via `scale_coordinate_args()` (`friday_harness/runtime/policy.py`) using `EnvironmentState.dimensions` and `EnvironmentState.origin` inside `ToolExecutor` and `LiveActionLoop` (0 LLM tokens), passing `coordinates_already_scaled=True` in `policy_ctx` so `FridayComputer` / `MouseController` never double-scale physical pixels. Keep `../friday-loop-train/scripts/data/v3_harness_contract.py` synced to `0–1000` labels.

---

## 3. Cross-Platform & CI Engineering Rules

OpenFriday CI runs on `ubuntu-latest`, `macos-latest`, and `windows-latest` (Python 3.10 & 3.11) with `FRIDAY_HEADLESS=1` and `QT_QPA_PLATFORM=offscreen`. All code and tests must respect these platform invariants:

### Linux (Headless / Qt / OCR)
- **Headless Guards:** `FRIDAY_HEADLESS=1` disables real subprocess/GUI launches (`OsController.is_headless()`). Always initialize process handles (`proc = None`) before conditional `Popen` calls and guard attribute access (`proc.pid if proc is not None else None`). In unit tests asserting mocked `subprocess.Popen` calls, explicitly patch `FRIDAY_HEADLESS=0`.
- **Qt Offscreen & OCR Dependencies:** PyQt6/PySide6 headless tests require `libegl1` and `libxcb-cursor0` (alongside `libgl1-mesa-dev`, `libxkbcommon-dev`, `xvfb`). OCR grounding tests require both the `tesseract-ocr` binary (plus `fonts-dejavu-core` on Linux) and the Python `pytesseract` package — gate OCR tests on both `shutil.which("tesseract")` and `importlib.util.find_spec("pytesseract") is not None`.
- **Import Paths:** Keep `pythonpath = [".", "Interface"]` in `pyproject.toml` so `pytest` resolves top-level and `Interface/` imports identically across OSes.

### macOS
- **Symlinked Temp Paths (`/var` → `/private/var`):** `tempfile` paths on macOS resolve under `/private/var/...`. Never compare raw string paths in assertions; always compare resolved paths (`Path(actual).resolve() == Path(expected).resolve()`).
- **`/var/folders/` Keyword False Positives:** macOS system temp directories (`/private/var/folders/...`) contain the substring `"folder"`, which triggers false-positive domain/milestone/action matches. Always normalize `(?:/private)?/var/folders/` to `/tmp/` before keyword matching (e.g., in `prompt_builder.py` and `auditor.py`).
- **Fonts:** Include macOS system font fallbacks (`/System/Library/Fonts/Helvetica.ttc`, `/System/Library/Fonts/Supplemental/Arial Bold.ttf`) in image/OCR rendering tests.

### Windows
- **8.3 Short Paths (`RUNNER~1`) & Drive Letters:** GitHub Windows runners use paths like `C:\Users\RUNNER~1\AppData\Local\Temp\...`. Never use unanchored `[/~]` regexes (which match `~1\...` mid-token). Always anchor POSIX root/home patterns with `(?<!\w)(?:/|~/)` and explicitly match Windows paths (``[A-Za-z]:\\[^\s'"`,;]+``). Check both `/` and `\` when distinguishing bare filenames from full paths.
- **No Raw Backslash Interpolation:** Never format file paths into synthesized Python/tool-call strings via `f'path="{p}"'` (backslashes like `\t`, `\n`, `\r`, `\u` corrupt the literal). Always serialize with `json.dumps(p)`, and use `path.as_posix()` when embedding paths inside inline `python -c` snippets.
- **PowerShell Execution (`TerminalController`):** On Windows, execute commands via `["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]` with `shell=False` (avoiding `cmd.exe` quoting breakage). Invoking a quoted executable path inside PowerShell requires the `&` call operator (e.g., `& 'C:\...\python.exe'`).
- **Binary & Venv Exclusion:** Windows venvs place executables under `Scripts/` with `.exe` suffixes. Normalize `\` to `/` and match `(?:\.exe)?$` plus `/scripts/` when filtering system/venv binaries in verification logic.
- **Portable OS Primitives:**
  - Use `os.devnull`, never `"/dev/null"`.
  - Use `sys.executable`, never hardcoded `"python3"`.
  - Account for `.exe` suffixes (e.g., `llama-server.exe`) and Windows font paths (`C:/Windows/Fonts/arialbd.ttf`, `arial.ttf`).
  - Guard POSIX-only tests (`AF_UNIX` sockets, `os.getuid()`, `os.kill(pid, 0)`, `stat.S_IXUSR`, `bash -n`, `rm -f` shell tests) with `@pytest.mark.skipif(sys.platform == "win32", ...)` or `@unittest.skipIf(sys.platform == "win32", ...)`.

---

## 4. Pre-Push Verification Protocol

Before pushing commits or opening a PR, run the exact CI checks locally:

1. **Syntax Check:**
   ```bash
   python3 -m py_compile bridge.py interactive.py
   python3 -c "import pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for d in ['friday_bridge', 'friday_harness', 'Interface', 'lfm3_inference_engines', 'scripts', 'tests'] for p in pathlib.Path(d).rglob('*.py') if 'bin' not in p.parts]"
   ```
2. **Lint Check (`flake8`):**
   ```bash
   flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
   flake8 . --max-line-length=127 --extend-ignore=E203,W503 --count --statistics --exit-zero
   ```
3. **Full Headless Test Suite (exact CI env):**
   ```bash
   FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -v tests/
   ```
4. **Simulate macOS `/var/folders/` Symlink `TMPDIR` (on Linux):**
   ```bash
   SIM_ROOT=$(mktemp -d)
   mkdir -p "$SIM_ROOT/private/var/folders/xx/ci_sim/T"
   ln -s "$SIM_ROOT/private/var" "$SIM_ROOT/var"
   TMPDIR="$SIM_ROOT/var/folders/xx/ci_sim/T" FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -q tests/
   ```
5. **Clean Working Tree Check:**
   Run `git status` and ensure no untracked logs, `.env*` files, crash dumps (`core.*`), caches, or model weights are staged or committed.

---

## 5. Recommended Cross-Platform Hardening Backlog

When touching path parsing, tool synthesis, or CI tooling, prefer these structural improvements over one-off patches:

1. **Centralized Path Utilities (`friday_harness/path_utils.py`):** Consolidate `WIN_OR_POSIX_PATH_RE`, `is_bare_filename()`, and `normalize_temp_paths()` (replacing duplicated `/var/folders/` substitutions and path regexes across `prompt_builder.py`, `auditor.py`, `planner.py`, `verifier.py`, and `inference_connector.py`).
2. **Synthetic Cross-Platform Regression Suite (`tests/test_cross_platform_paths.py`):** Feed synthetic macOS (`/private/var/folders/...`) and Windows (`C:\Users\RUNNER~1\...`) paths through `TaskContract`, `TaskPlanner`, `VerificationSubAgent`, `DeterministicAuditor`, and `InferenceConnector` on every OS so regressions fail locally in milliseconds.
3. **Structured Tool-Call Serializer in `InferenceConnector`:** Replace ad-hoc f-string tool synthesis with a helper that uniformly serializes every argument via `json.dumps(...)`.
4. **Shared Shell-Command Helper for Tests:** Wrap `sys.executable` with PowerShell's `& '...'` on Windows and `"..."` on POSIX in a reusable test helper.
5. **Single Local CI Entrypoint (`scripts/check_ci_local.py`):** Run `py_compile`, `flake8`, `download_models.py --dry-run`, and headless `pytest` (with an optional `--simulate-macos-tmpdir` flag) in one command mirroring `.github/workflows/ci.yml`.

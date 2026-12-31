# Contributing to OpenFriday

OpenFriday is an offline-first, strictly private, on-device multimodal desktop co-pilot engineered for sub-second motor control, OLED visual craft, and cross-platform OS parity.

---

## Non-Negotiable Engineering Rules

1. **Trust Pyramid Enforcement:** Push invariants down into types (`pyright`), static checks (`ruff`, `scripts/lint_guardrails.py`), property tests (`hypothesis`), and `scripts/verify.py`. Every bug fix must add a static check or test preventing recurrence.
2. **Never Run Destructive Shell or VCS Commands:** Never execute `rm -rf`, `rm -fr`, `rm -r`, `git reset --hard`, `git clean -f`, or `git restore .`.
3. **Never Commit Model Weights or Local Artifacts:** `*.gguf`, `*.safetensors`, `*.bin`, `*.pt`, `.venv/`, `logs/`, and `.env*` must never be committed. Use `python3 scripts/download_models.py` to fetch weights into `models/`.
4. **Zero Blocking on the Qt Main Thread (60 FPS):** Offload capture, audio, inference, and OS I/O to background workers; never block the GUI thread.
5. **Cross-Platform Parity & Canonical Paths:**
   - Resolve all writable paths through `friday_harness/paths.py`.
   - Compare paths with `Path(...).resolve()` (handles macOS `/var` -> `/private/var` symlinks).
   - Use `os.devnull` and `sys.executable` instead of `/dev/null` and `python3`.
   - Serialize interpolated paths with `json.dumps(...)` or `Path(...).as_posix()`.
6. **99% Comment Ban:** Write self-documenting code. Allow only public module docstrings and non-obvious OS-protocol/DSP invariants (`ioctl`/Wayland/AEC). Never add `# HACK`, `# workaround`, bare `# noqa`, or bare `# type: ignore`.
7. **Keep `docs/FEATURE_MAP.md` & Links Fresh:** Adding or moving modules requires updating [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md) (enforced by `scripts/lint_guardrails.py`).

---

## Runtime Engine

The persistent `FridayRuntimeService` is the sole production execution path for both Docked Mode and Friday Mode. Run `python3 scripts/probe_omni_backend.py` to inspect verified backend capabilities (`lfm3-rs` and `llama-server`).

---

## Development Setup

OpenFriday targets **Python 3.10+** across Linux, macOS, and Windows.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -r requirements.txt
python3 -m pip install -e ".[dev,voice]"
python3 scripts/download_models.py
```

---

## Repository Map

See [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md) for the live module index, state models, and verify commands.

| Directory | Stack | Boundary Invariant |
| :--- | :--- | :--- |
| `Interface/` | Python, PyQt6/PySide6 | OLED sidebar, orb, and vector `ActionHudOverlay`. Never imports `live_loop`, `turns`, or inference internals directly. |
| `friday_bridge/` | Python | `OmniAdapter` (`lfm3-rs` + `llama-server`), `AudioService` (16 kHz/24 kHz + AEC + `<100 ms` barge-in), CLI. |
| `friday_harness/` | Python | System 0 `FridayRuntimeService`, `PolicyBroker` + `GuiLease`, `v5` tools, `LiveActionLoop`, `TaskGraph`, persistent screen capture. |
| `lfm3_inference_engines/` | Python, `llama.cpp` | Local GGUF engine management and process supervision. |
| `scripts/` | Python, Bash, PowerShell | `verify.py`, `lint_guardrails.py`, cross-platform installers, model downloader, permission doctor. |
| `docs/` | Markdown | [docs/INSTALL.md](docs/INSTALL.md) and [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md). |
| `tests/` & `Interface/tests/` | Pytest, Hypothesis | Headless unit, contract, HUD, and property-based suites. |

---

## Pre-PR Verification

Use Conventional Commits (`feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `ci`, `chore`). Before opening a PR, run the exact CI command:

```bash
python scripts/verify.py all --simulate-macos-tmpdir
```

This runs:
1. `scripts/lint_guardrails.py` (AST boundaries, cross-platform rules, comment ban, `FEATURE_MAP.md` & markdown link checks)
2. `ruff check`
3. `pyright` (strict on runtime, contracts, and adapters)
4. `pytest` (`tests/` + `Interface/tests/` with `FRIDAY_HEADLESS=1`, `QT_QPA_PLATFORM=offscreen`, and simulated macOS symlinked `TMPDIR`)
5. `capture-bench` (`DisplayController` persistent ring buffer `p50 < 15 ms`)

---

## Reporting Issues & Proposals

- Bugs: [Bug Report Template](.github/ISSUE_TEMPLATE/bug_report.md)
- Features: [Feature Request Template](.github/ISSUE_TEMPLATE/feature_request.md)
- Pull Requests: [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md)

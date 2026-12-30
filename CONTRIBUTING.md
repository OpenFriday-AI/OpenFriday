# Contributing to OpenFriday

Thank you for your interest in contributing to **OpenFriday**! OpenFriday is an offline-first, strictly private, on-device multimodal desktop assistant engineered for sub-second responsiveness, clean visual craft, and cross-platform desktop integration.

This document outlines community guidelines, architectural contracts, coding standards, and pre-submission verification steps.

---

## Code of Conduct

OpenFriday is committed to providing a welcoming, inclusive, and harassment-free environment for everyone:
- Be respectful, courteous, and constructive in discussions, issues, and code reviews.
- Focus on privacy, reliability, security, performance, and accessibility.
- Gracefully accept constructive criticism and collaborate openly.

---

## Safety Rules & Engineering Invariants

1. **Never Run Destructive Shell or VCS Commands**:
   - Strictly prohibited: `rm -rf`, `rm -fr`, `rm -r`, `git reset --hard`, `git clean -f`, `git restore .`.
   - Prefer non-destructive archival or isolating temporary files outside tracked trees.
2. **Never Commit Large Model Weights (>1 GB)**:
   - Weights and binaries (such as `*.gguf`, `*.safetensors`, `*.bin`, `*.pt`) must never be committed to Git. Use `python3 scripts/download_models.py` to fetch model files into `models/`.
3. **Zero Blocking on GUI Thread (60 FPS Budget)**:
   - Keep the Qt main GUI thread responsive for animation and input.
   - Offload audio capture, transcription, model inference, and OS tool execution to background `QThread` workers with Qt signals.
4. **Compositor Window Movement**:
   - Floating windows cannot rely on `move(x, y)` alone under Wayland. Use native compositor handoff via `windowHandle()->startSystemMove()` with client-side drag fallback on X11, Windows, and macOS.
5. **Respect User Customizations & Canonical OS Paths**:
   - Resolve all writable paths through `friday_harness/paths.py` (separates read-only install dirs from writable per-user data).
   - Linux respects `$XDG_CONFIG_HOME/friday`, `$XDG_DATA_HOME/friday`, `$XDG_STATE_HOME/friday`, `$XDG_CACHE_HOME/friday`, and `$XDG_RUNTIME_DIR/friday`.
   - macOS uses `~/Library/Application Support/OpenFriday`, `~/Library/Caches/OpenFriday`, and `~/Library/Logs/OpenFriday` (preserving existing legacy `~/.config/friday` / `~/.local/share/friday`).
   - Windows uses `%APPDATA%\OpenFriday` (config) and `%LOCALAPPDATA%\OpenFriday` (data/models/bin/state/logs/cache).

---

## Runtime Engine

The shared persistent `FridayRuntimeService` (`FRIDAY_RUNTIME_ENGINE=runtime`) is the sole production execution path for both Docked Mode and Friday Mode. `FRIDAY_RUNTIME_ENGINE=legacy` remains only for targeted compatibility tests — see the removal checklist in [docs/LEGACY_CLEANUP.md](docs/LEGACY_CLEANUP.md).

Run `python3 scripts/probe_omni_backend.py` to print the verified `LlamaServerOmniAdapter` capability matrix as JSON.

---

## Development Environment Setup

OpenFriday targets **Python 3.10+** across Linux, macOS, and Windows.

### 1. Fast Setup with Cross-Platform Scripts

#### Linux (Debian, Ubuntu, Fedora, Arch, openSUSE)
```bash
bash scripts/install_linux.sh
```

#### macOS (Apple Silicon & Intel)
```bash
bash scripts/install_macos.sh
```

#### Windows 10/11 (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
```

### 2. Manual Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -r requirements.txt
python3 -m pip install -e ".[dev,voice]"

# Fetch foundation models (LiquidAI LFM3-Omni-2B GGUF)
python3 scripts/download_models.py
```

---

## Architectural & Directory Guidelines

| Directory / File | Stack | Architectural Invariant |
| :--- | :--- | :--- |
| `Interface/` | Python 3.10+, PyQt6/PySide6 | OLED monochrome docked sidebar & pill UI, FreeDesktop/D-Bus integration. Never block the GUI thread. |
| `friday_bridge/` | Python 3.10+ | OmniAdapter (`llama.cpp`), `AudioService` (16 kHz/24 kHz + AEC + barge-in), Whisper STT, and thin headless CLI (`cli.py`). |
| `friday_harness/` | Python 3.10+ | Persistent runtime (`FridayRuntimeService`), fail-closed `PolicyBroker`, `paths.py`, `os_permissions.py`, sandbox, and cross-platform tools. |
| `lfm3_inference_engines/` | Python, `llama.cpp` | Local GGUF inference via `llama-server`, CLI binaries, or `llama-cpp-python` (searches repo + user bin dirs). |
| `models/` | GGUF | Source-checkout model storage (excluded from Git; packaged builds use per-user OS data dirs). |
| `packaging/` | udev, plist, ISS, deb/rpm/PKGBUILD | Linux `uaccess` udev/modules-load rules, macOS `Info.plist`/`entitlements.plist`/`.dmg`, Windows `openfriday.manifest`/Inno Setup. |
| `scripts/` | Bash, PowerShell, Batch, Python | Cross-platform installers/runners, `check_permissions.py`, model & `llama.cpp` downloaders, and benchmark harness. |
| `docs/` | Markdown | Installation/permissions guide (`docs/INSTALL.md`), benchmarks (`docs/BENCHMARKS.md`), and harness guides. |
| `tests/` & `Interface/tests/` | Pytest / unittest | Deterministic headless test suite (`FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen`). |

---

## Git & Development Workflow

- Use Conventional Commits (`feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `ci`, `chore`).
- Verify changes against the checklist below before opening a pull request.

### Pre-Pull Request Verification Checklist

CI runs on Ubuntu, macOS, and Windows (Python 3.10 & 3.11) with `FRIDAY_HEADLESS=1` and `QT_QPA_PLATFORM=offscreen`. Verify locally before opening a PR:

- [ ] **Python Syntax Validation:**
  ```bash
  python3 -m py_compile bridge.py interactive.py
  python3 -c "import pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for d in ['friday_bridge', 'friday_harness', 'Interface', 'lfm3_inference_engines', 'scripts', 'tests'] for p in pathlib.Path(d).rglob('*.py') if 'bin' not in p.parts]"
  ```
- [ ] **Lint Check (`flake8`):**
  ```bash
  flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
  flake8 . --max-line-length=127 --extend-ignore=E203,W503 --count --statistics --exit-zero
  ```
- [ ] **Unit & Integration Tests (CI Headless Mode):**
  ```bash
  FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -v tests/ Interface/tests/
  ```
  > **Note (Linux Qt & OCR tests):** On Ubuntu/Debian, install `libegl1`, `libxcb-cursor0`, `tesseract-ocr`, and `fonts-dejavu-core` (plus `pip install pytesseract`) so Qt offscreen and OCR grounding tests run instead of skipping.
- [ ] **Downloader & Permission Doctor Validation:**
  ```bash
  python3 scripts/download_models.py --help
  python3 scripts/download_models.py --dry-run
  python3 scripts/check_permissions.py --json
  ```
- [ ] **Cross-Platform Test Hygiene:**
  - Compare paths with `Path(...).resolve()` (handles macOS `/var` → `/private/var` symlinks).
  - Use `os.devnull` and `sys.executable` instead of `/dev/null` and `python3`.
  - Serialize interpolated paths with `json.dumps(...)` (prevents Windows backslash escape corruption).
  - Skip POSIX-only tests (`AF_UNIX`, `os.getuid`, `bash -n`, `rm -f`, `stat.S_IXUSR`) on `sys.platform == "win32"`.
- [ ] **No Weights, Crash Dumps, Logs, or Secrets Staged:**
  Verify `git status` contains zero `models/`, `.venv/`, `logs/`, `.env*`, `core.*`, or personal filesystem paths.

---

## Reporting Issues & Requesting Features

- For bugs, use the [Bug Report Template](.github/ISSUE_TEMPLATE/bug_report.md).
- For proposals, use the [Feature Request Template](.github/ISSUE_TEMPLATE/feature_request.md).

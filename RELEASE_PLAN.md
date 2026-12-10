# OpenFriday v0.2 (0.2.0) — First Release Plan & Durability Checklist

> **Scope:** First shippable release of the **Friday Harness** (`friday_harness`, `friday_bridge`, `lfm3_inference_engines`) and **Friday Interface** (`Interface/friday_ui`).  
> **Target Platforms:** Windows 10/11, macOS (Apple Silicon & Intel), Linux (Debian, Ubuntu, Fedora, Arch).  
> **Distribution:** Both **hardened one-click script installers** and **native packages / standalone bundles** (PyInstaller + `.deb`, `.rpm`, Arch `PKGBUILD`, macOS `.app`/`.dmg`, Windows Inno Setup `.exe`, GitHub Releases CI).  
> **Automated Gate Status:** **607 passed, 0 failed** (`tests/` + `Interface/tests/`), `0` fatal `flake8` errors, `py_compile` clean, `bash -n` clean, dry-run checks clean.

---

## Release Workstreams & Checklist

### 1. Cross-Platform Installers & Native Packaging (`installer-packagers`)
- [x] **Cross-platform `llama.cpp` (`llama-server`) provisioning (`scripts/install_llama_cpp.py`)**
  - Stdlib-only OS/arch/GPU (`metal`/`cuda`/`vulkan`/`cpu`) auto-detection, existing binary check (`lfm3_inference_engines/bin/` + `PATH`), `--dry-run`, `--force`, `--target-dir`, `--version`, `--backend`, `--verify-sha256`, path-traversal-safe archive extraction, and platform fallback guidance.
- [x] **Hardened Script Installers & Unified Launchers**
  - [x] `scripts/install_linux.sh` — Verified package sets for **Debian, Ubuntu, Fedora, Arch**, and openSUSE; `--with-voice`, `--with-extras` (`faster-whisper`, `openpyxl`, `evdev`), `--skip-llama`; `llama-server` setup + `.desktop`, SVG icon, and D-Bus registration.
  - [x] `scripts/install_macos.sh` — Apple Silicon (`arm64`) & Intel (`x86_64`), Homebrew deps + `llama.cpp` provisioning, `--with-voice`/`--with-extras`/`--skip-llama`/`--no-app-bundle`, clickable `~/Applications/OpenFriday.app` wrapper, Accessibility / Screen Recording / Microphone permission guidance.
  - [x] `scripts/install_windows.ps1` — Python 3.10+ detection, `.venv`, deps + `-WithVoice`/`-WithExtras`/`-SkipLlama`/`-NoShortcuts`, `install_llama_cpp.py`, Start Menu & Desktop `.lnk` shortcuts.
  - [x] Unified `scripts/run_linux.sh`, `scripts/run_macos.sh`, and `scripts/run_windows.bat` to launch the native desktop UI (`Interface/interface.py`) by default and route `--daemon`/`--cli`/`--status`/`--prompt` to `bridge.py`.
- [x] **Native Bundles & OS Packages (`packaging/` + `Interface/friday.spec`)**
  - [x] Updated `Interface/friday.spec` and `Interface/build_dist.py` (`--check-only`, `--version`) to bundle `friday_ui`, `friday_harness` (including `roles/*.md`), `friday_bridge`, `lfm3_inference_engines`, and `Interface/data`.
  - [x] Debian / Ubuntu `.deb` (`packaging/debian/control`, `postinst`, `build_deb.sh`).
  - [x] Fedora `.rpm` (`packaging/rpm/openfriday.spec`, `build_rpm.sh`).
  - [x] Arch Linux `PKGBUILD` (`packaging/arch/PKGBUILD`).
  - [x] macOS `.app` & `.dmg` (`packaging/macos/Info.plist`, `build_dmg.sh`).
  - [x] Windows Inno Setup installer (`packaging/windows/openfriday.iss`).
  - [x] GitHub Actions Release workflow (`.github/workflows/release.yml`) building all OS artifacts + `SHA256SUMS.txt` on `v*` tags.
- [x] Automated installer & packaging contract tests (`tests/test_installers_and_packaging.py` — 20 passed).

### 2. Live Visual Interaction Overlay & App/Tray Icon Redesign (`visual-overlay-icon`)
- [x] **Live Visual Interaction Overlay (`Interface/friday_ui/ui/action_hud.py`)**
  - Click-through full-screen/virtual-desktop `_VisualInteractionCanvas` + floating pill preserving all existing `ActionHudOverlay` methods.
  - Animated OLED-monochrome **target bounding rectangles** with corner brackets, **click ripples**, **cursor motion trails**, **drag vectors**, **typing indicators**, `display.model_to_physical` coordinate mapping, and concise **subagent action callouts** (`MediaAgent · Click Search`, `GuiAgent · Type "Speak Now"`) with smooth fade-out.
- [x] **App, Tray & Launcher Icon Redesign**
  - Replaced legacy `Interface/data/icons/io.friday.assistant.svg` with an OLED monochrome squircle + symmetric 5-bar synth-wave emblem crisp from 16px to 128px+.
  - Updated `Interface/friday_ui/ui/tray.py` with `QSvgRenderer` multi-size/HiDPI rasterization (`16..128px`) and procedural fallback.
- [x] Headless PyQt6 render & behavior tests (`Interface/tests/test_action_hud_overlay.py` — 9 passed, `Interface/tests/test_app_icon.py` — 8 passed).

### 3. Interface Polish, Right-Edge Docking & Multi-Message Stability (`ui-docking-stability`)
- [x] **Reliable Right-Edge Docking**
  - Hardened `DesktopAssistantWindow` & `AssistantWindow` active-monitor resolution (`_target_screen()`), `availableGeometry()` clamping for panel/taskbar insets & HiDPI/negative-offset multi-monitors, live `screenChanged`/`availableGeometryChanged`/`geometryChanged` watchers, and floating rect preservation across `float <-> dock <-> collapse`.
- [x] **Sidebar Decluttering & Synth Wave Polish**
  - Tightened `DesktopView` padding/chrome, guarded `VoiceOrb` timers on hide/reduced-motion, and polished `AcousticWave` damped state transitions across `IDLE`, `THINKING`, `SPEAKING`, `LISTENING`.
- [x] **Multi-Message & Lifecycle Stability**
  - Hardened `QThread` retirement, stale-signal suppression, `ExecutionControl` / `HarnessExecutionWorker` cancel & approval races, and `shutdown_workers()` timer/executor teardown.
- [x] Headless docking & stability stress tests (`Interface/tests/test_docking_and_stability.py` — 13 passed).

### 4. Harness Metrics Sign-Off, Eval Verification & Repo Hygiene (`harness-release-audit`)
- [x] Audited the 9 uncommitted files on `dev` (metrics, trajectory recording, thinking-mode support, `verify_20_daily_tasks.py`) and fixed a `LlamaServerClient` kwargs backward-compatibility regression.
- [x] Added structured overlay metadata (`build_overlay_metadata`, `attach_overlay_metadata`, `AgentEvent.data` alias) across `friday_harness/events.py`, `agent_loop.py`, and `subagents.py`.
- [x] Reconciled `pyproject.toml`, `Interface/pyproject.toml`, `Interface/friday_ui/__init__.py`, and all packaging manifests at `0.2.0` (`v0.2`), removed stray core dump (`Interface/core.2`), and updated `README.md` (15 role prompts, metrics/trajectory, cross-platform installers & native packages).
- [x] Fixed two CI-blocking `flake8` `F821` lint errors (`Interface/friday_ui/core/request_context.py`, `tests/test_installers_and_packaging.py`).

### 5. Wave 2 Integration & Automated Release Gate (Coordinator)
- [x] Wired structured `AgentEvent` overlay metadata (`payload["overlay"]`, `target_point`, `end_point`, `target_rect`, `canvas_size`, `coordinate_space`) directly from `AssistantWindow.apply_agent_event()` into `ActionHudOverlay.handle_agent_event()`.
- [x] Verified end-to-end with `test_structured_harness_overlay_payload_integration`.
- [x] Full verification gate passed:
  - `pytest tests/ Interface/tests/`: **607 passed, 0 failed**
  - `flake8 --select=E9,F63,F7,F82`: **0 errors**
  - `py_compile`: **0 errors**
  - `bash -n` on all `.sh` scripts & `PKGBUILD`: **0 errors**
  - `download_models.py --dry-run`, `install_llama_cpp.py --dry-run`, `Interface/build_dist.py --check-only`: **all passed**

---

## Final Host-Only Manual Sign-Off (Before Tagging `v0.2`)

These items require a live desktop session / target OS hardware outside the headless sandbox:
- [x] **Remove stray core dump**: Removed `Jarvis/Interface/core.2` (58 MB).
- [ ] **Live Linux Desktop Check**: Run `bash Interface/run.sh --install-launcher`, launch from app menu, verify Wayland/X11 right-edge docking, live `ActionHudOverlay` highlights, physical microphone + screen-consent flow, and a live 20-task run against `llama-server`.
- [ ] **Target OS Smoke Tests**: Run `scripts/install_windows.ps1`, `scripts/install_macos.sh`, and Linux installers on clean VMs/containers (Debian/Ubuntu, Fedora, Arch), or trigger `.github/workflows/release.yml` via `workflow_dispatch`.
- [ ] **Git Release**: Commit verified changes on `dev`, merge `dev` → `main`, and push tag `v0.2` (or `v0.2.0`) to trigger the GitHub Release build.

# OpenFriday — On-Device Multimodal Desktop Assistant

[![CI](https://github.com/OpenFriday/OpenFriday/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFriday/OpenFriday/actions/workflows/ci.yml)
[![Python: >=3.10](https://img.shields.io/badge/Python-%3E%3D%203.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-informational.svg)]()
[![Offline-First](https://img.shields.io/badge/Privacy-100%25%20Offline%20First-success.svg)]()
[![Inference: llama.cpp](https://img.shields.io/badge/Inference-llama.cpp-green.svg)](https://github.com/ggerganov/llama.cpp)
[![Model: LFM3-Omni-2B](https://img.shields.io/badge/Model-LFM3--Omni--2B%20GGUF-orange.svg)](https://huggingface.co/LiquidAI/LFM3-Omni-2B)
[![GUI: PyQt6 / PySide6](https://img.shields.io/badge/GUI-PyQt6%20%7C%20PySide6%20(60%20FPS)-blueviolet.svg)]()

> **OpenFriday** is an offline-first, strictly private, cross-platform desktop AI assistant.
> Speak *"Hey Friday"* or press `Meta+Space`, and OpenFriday slides into view as an OLED monochrome docked workspace with a 60 FPS circular acoustic wave core and autonomous local computer-use execution—with zero telemetry and zero cloud dependencies.

---

## Highlights

- **OLED Monochrome Docked Sidebar (`Interface/`)**: High-contrast `#0D0D0D` / `#141414` PyQt6/PySide6 desktop workspace with 4 interactive circular Siri synth wave logos (`Whisper`, `Chromatic`, `Harmonic`, `Braided`), live task telemetry, execution sub-task checklist, response stream, and command composer, plus a compact collapse-to-orb pill mode.
- **Instant Summoning**: Voice-activated via *"Hey Friday"* or triggered via `Meta+Space` global hotkey.
- **Multimodal by Design**: Powered by LiquidAI's `LFM3-Omni-2B` foundation model (`GGUF` + `mmproj`) supporting text, synchronized audio, and desktop screen capture.
- **Cross-Platform IPC & Compositor Support**: Unified IPC layer supporting POSIX UNIX Domain Sockets, Freedesktop D-Bus on Linux, and `QLocalServer`/`QLocalSocket` / Windows Named Pipes, with native Wayland `startSystemMove()` and client-side drag fallback.
- **Minimal Resource Footprint**: Operates with a dual GGUF pair consuming only **~1.29 GB on disk** (`LFM3-Omni-2B-Q4_K_M.gguf` + `mmproj-LFM3-Omni-2B-Q4_K_M.gguf`).
- **Plan-and-Execute 1-by-1 Specialist Subagents & Safety Policy**: Decomposes single- and multi-domain requests into structured plans executed sequentially by 11 scoped specialist subagents (`FileOps`, `CodeAgent`, `EmailAgent`, `CalendarOps`, `DocWriter`, `BrowserAgent`, `MediaAgent`, `CommsAgent`, `DailyOps`, `SystemAgent`, `GuiAgent`) using native `LFM3-Omni-2B` `<tools>` prompting, a shared blackboard, deterministic auditing, and fail-closed `SafetyPolicy` + inline UI `ApprovalCard` gating (see [`friday_harness/README.md`](friday_harness/README.md) and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).
- **Live Interface Reflection & Stop Control**: Typed `AgentEvent` telemetry drives real-time phase badges (`PLANNING`, `SUBAGENT`, `AUDITING`, `APPROVAL REQUIRED`), per-step specialist tags and timers, in-flight tool traces, interactive Approve/Deny confirmation cards, and a one-click `Stop` cancel button across both IPC (`bridge.py`) and in-process UI runs.
- **Zero Cloud Dependencies**: 100% on-device inference via `llama.cpp` across GPU backends (Vulkan / Metal / Direct3D) and multi-threaded CPUs (AVX2 / AVX-VNNI / NEON).

---

## System Topology

```mermaid
flowchart TD
    subgraph TriggerLayer ["Triggers & Input Events"]
        HW["Wake Word ('Hey Friday')"] --> IPC
        HK["Global Hotkey (Meta+Space)"] --> IPC
        CLI["CLI / Tray Event"] --> IPC
        IPC["Universal IPC Channel\n(UNIX Sockets / D-Bus / Windows Named Pipes)"]
    end

    subgraph DesktopLayer ["Desktop Interface Layer (Interface/friday_ui)"]
        IPC --> UI["AssistantWindow (OLED Monochrome Sidebar)"]
        UI --> WV["AcousticWave (4 Circular Synth Wave Modalities)"]
        UI --> HC["CurrentTaskCard, HarnessCard & ApprovalCard"]
        UI --> TI["TranscriptCard & BottomInputBar (Send / Stop)"]
    end

    subgraph WorkerLayer ["Asynchronous Background Workers (QThread)"]
        UI <-->|16 kHz Audio Stream| ACW["AudioCaptureWorker (sounddevice + Faster-Whisper)"]
        UI <-->|AgentEvent & HITL| IW["HarnessExecutionWorker (TaskPlanner + 1-by-1 Subagents)"]
    end

    subgraph EngineLayer ["Local Inference Engine (lfm3_inference_engines/)"]
        IW <--> LCPP["llama.cpp / GGML Inference Core"]
        LCPP -->|Vulkan / Metal / CUDA| GPU["Local GPU Offload"]
        LCPP -->|AVX2 / AVX-VNNI / NEON| CPU["Multi-threaded CPU"]
    end

    subgraph ModelLayer ["Dual GGUF Pair (models/LFM3-Omni-2B-GGUF/)"]
        LCPP --- GGUF["LFM3-Omni-2B-Q4_K_M.gguf (~1.02 GB)"]
        LCPP --- MMPROJ["mmproj-LFM3-Omni-2B-Q4_K_M.gguf (~0.27 GB)"]
    end
```

---

## Hardware Execution Targets

OpenFriday uses `llama.cpp` for local hardware-accelerated inference:

| Execution Target | Acceleration Engine | Precision | Notes |
| :--- | :--- | :---: | :--- |
| **Linux GPU** | Mesa / Vendor Vulkan | `Q4_K_M` | Offloaded layers (`-ngl 99`) |
| **Apple Silicon (M1-M4)** | Apple Metal Framework | `Q4_K_M` | Unified memory offload |
| **Windows GPU** | Vulkan / Direct3D | `Q4_K_M` | Offloaded GPU layers |
| **Desktop / Laptop CPU** | Vectorized AVX2 / AVX-VNNI / NEON | `Q4_K_M` | Multi-threaded CPU execution |

---

## One-Click Quickstart

### Prerequisites: `llama.cpp` Runtime

To run local GGUF inference (beyond `simulation` mode), ensure `llama-server` / `llama-cli` (or `llama-cpp-python`) is available on your `PATH` or inside `lfm3_inference_engines/bin/`:
- **macOS**: `brew install llama.cpp`
- **Linux / Windows**: Install `llama.cpp` via your package manager, download a release build into `lfm3_inference_engines/bin/`, or install Python bindings (`pip install llama-cpp-python`).

### Linux (Debian, Ubuntu, Fedora, Arch, openSUSE)

1. **Install system dependencies, virtual environment & models:**
   ```bash
   bash scripts/install_linux.sh
   ```
2. **Launch OpenFriday:**
   ```bash
   bash scripts/run_linux.sh
   # Or launch the desktop sidebar UI directly:
   bash Interface/run.sh
   ```

### macOS (Apple Silicon M1-M4 & Intel x86_64)

1. **Install dependencies & download models:**
   ```bash
   bash scripts/install_macos.sh
   ```
2. **Launch OpenFriday:**
   ```bash
   bash scripts/run_macos.sh
   ```
   *Ensure Terminal/iTerm is granted Accessibility, Screen Recording, and Microphone permissions in System Settings -> Privacy & Security.*

### Windows (Windows 10 / 11)

1. **Install Python environment & models (PowerShell):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
   ```
2. **Launch OpenFriday:**
   Double-click `scripts\run_windows.bat` or run:
   ```cmd
   scripts\run_windows.bat
   ```

---

## CLI, Interactive Chat & Bridge Modes

```bash
# Start the voice/automation daemon
python3 bridge.py

# Check system, UI, and inference engine connectivity
python3 bridge.py --status

# Submit a direct prompt
python3 bridge.py --prompt "Organize my Downloads folder by file type"

# Launch interactive terminal chat against local llama-server
python3 interactive.py --system "You are Friday, a concise assistant"
```

---

## Model Downloader (`scripts/download_models.py`)

`scripts/download_models.py` uses Python's standard library only (zero external dependencies) with HTTP Range resume, SHA-256 verification, read-only (`0444`) weight protection, and disk space pre-flight checks:

```bash
# Check model status and disk space without downloading
python3 scripts/download_models.py --dry-run

# Download or resume both backbone and multimodal projector
python3 scripts/download_models.py

# Download only the language/audio backbone
python3 scripts/download_models.py --model-only backbone
```

---

## Repository Structure

```text
OpenFriday/
├── .github/                     # GitHub Actions CI matrix workflow & issue/PR templates
├── Interface/                   # PyQt6/PySide6 OLED monochrome desktop sidebar & D-Bus service
│   ├── friday_ui/               # Core config, XDG paths, i18n, task model, UI widgets & waves
│   ├── data/                    # Freedesktop .desktop, D-Bus .service, AppStream & SVG icon
│   ├── interface.py             # Unified desktop UI entrypoint
│   └── run.sh                   # Cross-venv Python Qt launcher
├── friday_bridge/               # Cross-platform IPC layer, wake-word DSP, Whisper STT & orchestrator
├── friday_harness/              # TaskPlanner, 11 specialist subagents, AgentEvent bus, SafetyPolicy & tools
├── lfm3_inference_engines/      # llama.cpp GGUF inference engine & benchmark runner
├── models/                      # Local GGUF weights directory (gitignored)
├── scripts/                     # OS installers/runners, model downloader & 20-task verifier
├── tests/                       # Headless pytest unit, security & integration test suite
├── docs/                        # Benchmark notes and calibration documentation
├── bridge.py                    # Root bridge daemon CLI entrypoint
├── interactive.py               # Interactive terminal chat CLI
├── pyproject.toml               # Unified project metadata & dependency specification
├── requirements.txt             # Core Python runtime dependencies
├── AGENTS.md                    # Development & UI design guidelines
├── CONTRIBUTING.md              # Contributor setup & PR verification checklist
├── pending.md                   # Roadmap & pending next steps
└── LICENSE                      # MIT License
```

---

## Desktop Controls & Keyboard Shortcuts

| Shortcut / Trigger | Action | Mechanism |
| :--- | :--- | :--- |
| **`Meta+Space`** | Summon / Toggle OpenFriday | Universal IPC (`Toggle` command) |
| **Click Header / Drag** | Move sidebar window | Wayland `startSystemMove()` with mouse drag fallback |
| **`1` - `4` / `W` / Right-Click** | Switch wave logo (`Whisper`, `Chromatic`, `Harmonic`, `Braided`) | Updates `WaveStyle` & persists via `ConfigManager` |
| **Click Mic / `Space`** | Toggle Microphone | Transitions between `Idle` and `Listening` |
| **Composer Input (`Enter`)** | Submit text command | Dispatches to `HarnessExecutionWorker` |
| **Settings Cog** | Preferences & Collapse Pill | Language, opacity, wave style, or compact orb pill |
| **`Esc` or Close** | Dismiss to Tray | Hides sidebar while keeping tray/daemon resident |

---

## Contributing & Verification

Please review [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md) before submitting changes. Core checks:

```bash
python3 -m py_compile bridge.py interactive.py
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
QT_QPA_PLATFORM=offscreen pytest -v tests/
```

## License

This project is licensed under the [MIT License](LICENSE). Model weights are subject to the [LiquidAI Community License](https://huggingface.co/LiquidAI/LFM3-Omni-2B).

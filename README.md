<div align="center">

# OpenFriday

**A private, offline-first AI desktop assistant that sees, listens, and acts on your computer — 100% on-device.**

[![CI](https://github.com/OpenFriday-AI/OpenFriday/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFriday-AI/OpenFriday/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![Platforms](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-2f81f7)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[Quick Start](#quick-start) · [What It Can Do](#what-can-it-do) · [CLI Usage](#cli--headless-usage) · [How It Works](#how-it-works) · [Troubleshooting](#troubleshooting) · [Contributing](#contributing--testing)

</div>

---

OpenFriday runs entirely on your machine using a compact **~1.3 GB** local multimodal model ([LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) via `llama.cpp`). Summon it with a keyboard shortcut (`Meta+Space` on Linux, tray/custom hotkey on macOS/Windows) or switch into **Friday Mode** to talk or type, and watch it plan, execute, and verify desktop tasks — with **zero cloud AI APIs** and **zero telemetry by default** (100% strictly opt-in, client-side PII-redacted).

> **Preview (`v0.4.2`):** OpenFriday currently runs on the stock ~1.3 GB `LFM3-Omni-2B` base checkpoint with live per-tick desktop vision in Friday Mode. Custom desktop computer-use SFT, recurrent-depth reasoning adapters, and native 24 kHz full-duplex voice output are actively training for upcoming releases.

---

## Why OpenFriday?

- **100% Local & Private** — Inference, live voice capture/barge-in, Whisper speech-to-text, and tool execution stay on your hardware. No API keys, no subscriptions, no data leaving your machine.
- **Lightweight (~1.3 GB Model)** — Runs smoothly on everyday laptops and desktops using **CUDA**, **Vulkan**, **Apple Metal**, or multi-threaded **CPU** (AVX2 / NEON).
- **Safe by Default** — Risky or destructive actions (deleting files, emptying trash, sending messages, running sensitive shell commands) pause and ask for your explicit **Approve / Deny** confirmation. A one-click **Stop** button cancels any run immediately.
- **Transparent Execution** — Watch the live step-by-step plan, active phase, and on-screen action highlights as tasks execute and verify results.

---

## What Can It Do?

| Category | Example Prompts |
| :--- | :--- |
| **Files & Folders** | *"Organize my Downloads folder by file type"*, *"Rename draft.txt to final.txt and move it to Archive"* |
| **Email & Messaging** | *"Check my unread emails and clear spam"*, *"Draft a reply to Sarah about the Q3 slides"* *(drafts only — never sends without approval)* |
| **Notes & Documents** | *"Draft a summary report from notes.md"*, *"Create a budget spreadsheet at ~/Documents/q4.csv"* |
| **Calendar & Todos** | *"Check my schedule for today"*, *"Schedule a meeting 'Design Sync' at 15:00"*, *"Set a reminder to review PRs at 16:30"* |
| **Media & Web** | *"Play ambient rain on YouTube"*, *"Play local music from ~/Music"*, *"Look up Python asyncio documentation"* |
| **Code & Terminal** | *"Fix the bug in calc.py and run pytest"*, *"Check git status and summarize uncommitted changes"* |

> *Email, calendar, todos, and notes work against local storage/connectors or via GUI automation of your installed desktop apps — no cloud AI backend required.*

---

## Quick Start

**Requirements:** Python 3.10+, 4–8 GB RAM, ~3 GB free disk space (for `.venv`, `llama-server`, and the ~1.3 GB model). Optional NVIDIA (CUDA), AMD/Intel (Vulkan), or Apple Silicon (Metal) GPU for faster inference.

### 1. Clone the repository

```bash
git clone https://github.com/OpenFriday-AI/OpenFriday.git
cd OpenFriday
```

### 2. Install & run

Each installer creates a `.venv`, provisions `llama-server` for your hardware, and downloads the local model automatically.

#### Linux (Ubuntu, Debian, Fedora, Arch)
```bash
bash scripts/install_linux.sh
bash scripts/run_linux.sh
```

#### macOS (Apple Silicon & Intel)
```bash
bash scripts/install_macos.sh
bash scripts/run_macos.sh
```
> **macOS Permissions:** Grant OpenFriday (or your terminal app) **Accessibility**, **Screen Recording**, and **Microphone** access under *System Settings → Privacy & Security*.

#### Windows (10 / 11 PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
scripts\run_windows.bat
```

> **Native Packages:** Pre-built `.deb`, `.rpm`, Arch `PKGBUILD`, macOS `.dmg`, and Windows `.exe` installers are defined in `packaging/` and published on [GitHub Releases](https://github.com/OpenFriday-AI/OpenFriday/releases).

---

## CLI & Headless Usage

Activate the virtual environment first (`source .venv/bin/activate` on Linux/macOS, `.venv\Scripts\activate` on Windows), or use the OS runner scripts (`bash scripts/run_linux.sh --daemon` / `--cli --status`):

```bash
# Start the background voice & automation daemon
python3 bridge.py

# Check UI, audio, and local inference connectivity
python3 bridge.py --diagnostics

# Run a single command directly from the terminal
python3 bridge.py --prompt "Organize my Downloads folder by file type"

# Start an interactive terminal chat against local llama-server
python3 interactive.py
```

<details>
<summary><strong>Model Downloader & llama.cpp Options</strong></summary>

Both helpers support `--dry-run` so you can inspect detected hardware and disk space before downloading anything:

```bash
# Inspect detected OS/GPU backend (CUDA / Vulkan / Metal / CPU) for llama-server
python3 scripts/install_llama_cpp.py --dry-run

# Check model status & disk space (stdlib-only, SHA-256 verified, resumable)
python3 scripts/download_models.py --dry-run

# Download or resume both model files (~1.02 GB backbone + ~0.27 GB multimodal projector)
python3 scripts/download_models.py
```

</details>

---

## How It Works

```text
Docked Mode (Agent) / Friday Mode (Live Motor) / CLI  ──►  RuntimeBridge  ──►  FridayRuntimeService (System 0: EventBus · PolicyBroker · Perception · Audio)  ──►  TurnRunner / LiveActionLoop  ──►  Core Tools / MCP / OS Sandbox
```

1. **Shared System-0 Runtime, Isolated Mode Contexts** — Both **Docked Mode** (`docked`, right-edge sidebar) and **Friday Mode** (`friday_mode`, detached Skydive-style floating orb/pill) share one deterministic `FridayRuntimeService` (`OmniAdapter`, `MemoryCore`, `PolicyBroker`, `PerceptionService`, `AudioService`), while running **two completely separate model contexts and toolsets**: **Docked Mode** is a persistent `<think>`-enabled agent/orchestrator (Core-24 + Knowledge + MCP), whereas **Friday Mode** opens a fresh, rolling live-stream context with zero `<think>`, per-tick live desktop screenshots via `/v1/chat/completions`, continuous hands-free voice listening, 7 pure desktop tools (`click`, `drag`, `scroll`, `type_text`, `press_key`, `highlight`, `wait`), and direct plain-text replies routed by Settings to voice or anchored dark OLED bubbles.
2. **Execute with Guardrails** — Runs the 24 core local primitives, knowledge tools (`memory_search`, `web_search`, `fetch_page`, `local_doc_search`), and dynamically connected MCP servers under fail-closed `PolicyBroker` + OS sandboxing (`bwrap` / `sandbox-exec`), pausing for your single-authority **Approve / Deny** decision on mutating or external actions.
3. **Verify & Remember** — Checks real outputs (files on disk, exit codes, coordinate-bound screen state) before reporting completion, and stores redacted episodic outcomes in local SQLite WAL + FTS5 memory.

<details>
<summary><strong>Hardware Support & Repository Layout</strong></summary>

### Supported Hardware Backends (`llama.cpp` · `Q4_K_M`)

| Target | Acceleration |
| :--- | :--- |
| **Linux / Windows (NVIDIA)** | CUDA (`-ngl 99`) |
| **Linux / Windows (AMD / Intel)** | Vulkan (`-ngl 99`) |
| **Apple Silicon (M1–M4)** | Metal (unified memory) |
| **CPU (all OSes)** | AVX2 / AVX-VNNI / NEON |

### Project Layout

```text
OpenFriday/
├── Interface/               # PyQt6/PySide6 Screen Mode sidebar, Friday Mode orb/pill, RuntimeBridge & HUD
├── friday_bridge/           # OmniAdapter (llama.cpp), AudioService (16k/24k + AEC + barge-in), Whisper STT & CLI
├── friday_harness/          # Persistent FridayRuntime, PolicyBroker, MemoryCore, PerceptionService, MCP & OS sandbox
├── lfm3_inference_engines/  # Local llama.cpp GGUF inference runner
├── scripts/                 # OS installers, runners, model/llama.cpp downloaders, capability probe & passive updater
├── packaging/               # .deb, .rpm, Arch PKGBUILD, macOS .dmg & Windows Inno Setup
├── docs/                    # Benchmarks and architecture guides
└── tests/                   # Cross-platform headless pytest suite & entrypoint-reachability guardrail
```

Docked uses [adaptive planning](docs/BENCHMARKS.md#docked-planning-and-specialist-routing) for selected text requests. Run all five [Fish benchmarks](docs/BENCHMARKS.md#fish-quick-start) with `fish scripts/benchmark_all.fish`.

Run `python scripts/benchmark_modes.py` for a quick Friday vs Docked context benchmark. See [mode benchmarks](docs/BENCHMARKS.md#friday-mode-and-docked-mode-benchmarks) for service replay and local model scoring, or run [end-to-end task completion benchmarks](docs/BENCHMARKS.md#6-end-to-end-task-completion-benchmarks-scriptsbenchmark_taskspy) with `python scripts/benchmark_tasks.py --adapter server --track all` (model GUI coordinates use normalized `0–1000` space scaled by System 0).

For deep architecture notes and benchmark results, see [`friday_harness/README.md`](friday_harness/README.md), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), and [`docs/harness_guides/README.md`](docs/harness_guides/README.md).

</details>

---

## Controls & Shortcuts

| Trigger | Action |
| :--- | :--- |
| **`Meta+Space`** *(Linux default)* | Show / hide OpenFriday *(use tray or custom hotkey on macOS/Windows)* |
| **`Space`** or **Mic button** | Start / stop listening |
| **`T`** | Focus the text input bar |
| **`Enter`** | Send typed command |
| **`1`–`4`** or **`W`** | Switch acoustic orb wave style |
| **`Ctrl+,`** or **Settings icon** | Open preferences & compact orb mode |
| **`Esc`** | Minimize to system tray |

---

## Troubleshooting

<details>
<summary><strong>Common Setup Issues (Mic, Permissions, Downloads)</strong></summary>

- **Microphone not detected in Friday Mode:** Verify your OS audio input device is selected and `sounddevice`/PortAudio is installed, then inspect audio status with `python3 bridge.py --diagnostics`.
- **macOS GUI automation or screen capture blocked:** Enable **Accessibility**, **Screen Recording**, and **Microphone** for OpenFriday (or your terminal) in *System Settings → Privacy & Security*.
- **Linux Wayland input permissions:** Native Wayland mouse and keyboard injection uses `/dev/uinput` directly (zero extra Python packages required) and requires membership in the `input` group (or write access to `/dev/uinput`).
- **Runtime logs:** Desktop runtime and Friday Mode tick logs are written to `$XDG_STATE_HOME/friday/logs/friday.log` (default `~/.local/state/friday/logs/friday.log`) as well as stderr/journald. Set `FRIDAY_LOG_LEVEL=DEBUG` for verbose diagnostics.
- **Interrupted model or `llama-server` download:** Both `scripts/download_models.py` and `scripts/install_llama_cpp.py` are idempotent and resumable — run with `--dry-run` first to inspect state, then re-run to resume.

</details>

---

## Contributing & Testing

Contributions are welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md) for setup, coding standards, and cross-platform CI rules.

```bash
# Run the full cross-platform test suite locally (matches CI)
FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -v tests/
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
```

## License

Licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`). Model weights follow the [LiquidAI Community License](https://huggingface.co/LiquidAI/LFM3-Omni-2B).

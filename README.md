<div align="center">

<img src="Interface/data/icons/io.friday.assistant.svg" alt="OpenFriday Logo" width="88" height="88" />

# OpenFriday

**Your local AI desktop co-pilot, running 100% on your own machine.**

[![CI](https://github.com/OpenFriday-AI/OpenFriday/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFriday-AI/OpenFriday/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![Platforms](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-2f81f7)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[Install](#install) · [Quick start](#quick-start) · [Permissions](#permissions) · [Architecture](#architecture) · [Docs](#documentation) · [Development](#development)

<br />

<img src="docs/assets/friday-mode-preview.png" alt="OpenFriday Friday Mode — Listening" width="286" />

</div>

<br />

OpenFriday runs on **Linux**, **macOS**, and **Windows** using a ~1.3 GB local model ([LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) via `llama.cpp` today and native `lfm3-rs` in development). No cloud AI, no API keys, no subscriptions. Update checks and telemetry are **off by default**.

> **Status (`v5` Harness Contract):** Full Skydive-parity `v5` motor harness, persistent screen capture ring buffer (`headless_ring` verified in CI; live PipeWire/ScreenCaptureKit/DXGI `<15 ms` benchmarks pending hardware runs), native `llama-server /v1/realtime` streaming audio (zero Whisper), `ultrafast` motor mode, `draw_overlay` vector HUD, and stateful `TaskGraph` orchestration are implemented and verified. Native `lfm3-rs` real-weight execution and `Friday v1` model checkpoints are in progress.

## Install

Requires **Python 3.10+**, **4–8 GB RAM**, and **~3 GB disk**. Run as a normal user (never `sudo` / Admin).

```bash
git clone https://github.com/OpenFriday-AI/OpenFriday.git && cd OpenFriday
```

```bash
bash scripts/install_linux.sh                                       # Linux
bash scripts/install_macos.sh                                       # macOS 12+
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1  # Windows 10/11
```

Native packages (`.deb`, `.rpm`, Arch `PKGBUILD`, `.dmg`, Windows `.exe`) live in [`packaging/`](packaging/) and [GitHub Releases](https://github.com/OpenFriday-AI/OpenFriday/releases). Full flags & paths: **[docs/INSTALL.md](docs/INSTALL.md)**.

## Quick start

```bash
bash scripts/run_linux.sh               # or run_macos.sh / scripts\run_windows.bat
python3 scripts/check_permissions.py    # or: Friday --check-permissions
```

Headless / CLI: pass `--daemon`, `--status`, or `--prompt "..."` to your runner script, or run `python3 interactive.py`.

## Permissions

Manage live checks in **Settings → Permissions**.

| OS | Default setup |
| :--- | :--- |
| **Linux (Wayland)** | Scoped `uaccess` rule for `/dev/uinput` (`pkexec bash packaging/linux/setup_uinput.sh`). No `input` group needed. Shipped in `.deb`/`.rpm`/`PKGBUILD`. |
| **macOS** | Accessibility, Screen Recording, Input Monitoring, Mic & Automation under *System Settings → Privacy & Security*. Ad-hoc signed — see [docs/INSTALL.md#macos](docs/INSTALL.md#macos). |
| **Windows** | Per-user installer (`asInvoker`, no UAC prompt). Data lives in `%LOCALAPPDATA%\OpenFriday`. Checks Mic privacy & VC++ runtime. |

## Architecture

- **System 0 (Deterministic · 0 LLM Tokens)** — Persistent `FridayRuntimeService`, single-writer `WorldState` reducer, 6-level priority `Scheduler`, fail-closed 5-tier `PolicyBroker` + `<100 ms` instant-revoke `GuiLease`, SQLite WAL + FTS5 `MemoryCore`, OS sandbox (`bwrap`/`sandbox-exec`), persistent ring-buffer `DisplayController`, and `AudioService`.
- **Friday Mode (`v5` System-1 Co-Pilot)** — Floating OLED orb/pill, hands-free voice steering, `ultrafast` motor profile, active foveation (`inspect_region`), click-through `draw_overlay` vector/keyframe HUD, and 11 normalized `0–1000` desktop tools (`click`, `drag`, `move_mouse`, `scroll`, `type_text`, `press_key`, `key_hold`, `wait`, `inspect_region`, `draw_overlay`, `delegate_docked`).
- **Docked Mode (System-2 Orchestrator)** — Right-edge sidebar agent with `<think>`, 24 core OS/file/terminal/browser tools, 4 knowledge delegation tools, stateful multi-step `TaskGraph` planner, and external/specialist models via `MCPManager`.

## Documentation

| Topic | Guide |
| :--- | :--- |
| Install flags, native packages, paths & permissions | [docs/INSTALL.md](docs/INSTALL.md) |
| Feature-to-code map & verify targets | [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md) |
| Model weights & checksum verification | [models/README.md](models/README.md) |
| Agent engineering rules & exit gates | [AGENTS.md](AGENTS.md) |
| Contributing & PR workflow | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[dev]"
python scripts/verify.py all --simulate-macos-tmpdir
```

`scripts/verify.py` runs `scripts/lint_guardrails.py`, `ruff`, `pyright`, headless `pytest` (`tests/` + `Interface/tests/` including `hypothesis` property suites), and `capture-bench` (`p50 < 15 ms`), emitting structured JSON.

## License

[MITNC-1.0](LICENSE) · Model weights: [LiquidAI Community License](https://huggingface.co/LiquidAI/LFM3-Omni-2B).

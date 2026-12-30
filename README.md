<div align="center">

# OpenFriday

**Your local AI assistant, running 100% on your own desktop.**

[![CI](https://github.com/OpenFriday-AI/OpenFriday/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFriday-AI/OpenFriday/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![Platforms](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-2f81f7)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[Install](#install) · [Quick start](#quick-start) · [Permissions](#permissions) · [Docs](#documentation) · [Development](#development)

</div>

OpenFriday runs on **Linux**, **macOS**, and **Windows** using a ~1.3 GB local model ([LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) via `llama.cpp`). No cloud AI, no API keys, no subscriptions. Update checks and telemetry are **off by default**.

> **Preview (`v0.4.5`):** Runs on the stock `LFM3-Omni-2B` base checkpoint. Custom computer-use and voice adapters are in training.  
> **2026-12-29 Runtime Hardening:** Fixed Friday Mode raw audio gating (including turn 2+ voice follow-ups past `<session_history>`), `get_compact_system_prompt(screen_ctx)` `TypeError` + normalized `0-1000` coord conflict, `<|startoftext|>` BOS + `<think></think>` prefix parity, and `unhandled_updates` stall-guard re-arming (`414 passed` in `tests/ Interface/tests/`). See `friday-loop-train/docs/pre_sft_audit_2026_12_29.md` for remaining follow-ups (`grammars.py` `<`/`</` escaping, `turns.py` continuation images, `context.py` multimodal token estimates).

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

## How it works

- **Docked Mode** — Right-edge sidebar agent (`<think>`, 24 core tools, knowledge tools, MCP).
- **Friday Mode** — Floating orb/pill with live screen vision, hands-free voice, and 7 desktop tools.
- **System 0 & Security** — Always-on `FridayRuntimeService` with fail-closed 5-tier `PolicyBroker`, instant-revoke `GuiLease`, untrusted-data isolation, `bwrap`/`sandbox-exec` sandboxing, and `127.0.0.1` loopback inference.

## Documentation

| Topic | Guide |
| :--- | :--- |
| Install flags, native packages, paths & permissions | [docs/INSTALL.md](docs/INSTALL.md) |
| Runtime, policy broker & tools | [friday_harness/README.md](friday_harness/README.md) |
| Desktop UI & Friday Mode | [Interface/README.md](Interface/README.md) |
| Benchmarks & harness guides | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/harness_guides/README.md](docs/harness_guides/README.md) |
| Container install matrix | [docker/install_matrix/README.md](docker/install_matrix/README.md) |
| Contributing & CI rules | [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md) |

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[dev,voice]"
FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -q tests/ Interface/tests/
```

## License

[MITNC-1.0](LICENSE) · Model weights: [LiquidAI Community License](https://huggingface.co/LiquidAI/LFM3-Omni-2B).

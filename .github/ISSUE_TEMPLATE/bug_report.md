---
name: Bug Report
about: Report an issue or unexpected behavior in OpenFriday
title: "[BUG] "
labels: ["bug"]
assignees: ""
---

### Describe the Bug
A clear and concise description of what the bug is.

### Environment & System Configuration
- **Operating System:** (e.g., Ubuntu 24.04 LTS, Arch Linux, macOS Sonoma 14.5, Windows 11 23H2)
- **Desktop Environment / Compositor:** (e.g., KDE Plasma 6 Wayland, GNOME 46 Wayland, Sway, macOS Quartz, Windows DWM)
- **Python Version:** (e.g., 3.10.12, 3.11.8, 3.12.3)
- **Qt Binding & Version:** (e.g., PyQt6 6.7.0)
- **Hardware Acceleration Target:** (e.g., Intel Arc GPU Vulkan, Apple Silicon Metal, Intel CPU AVX2/AVX-VNNI, Windows Direct3D/Vulkan)
- **OpenFriday Version / Git Commit:** (e.g., main branch, commit `abcdef1`)

### Steps to Reproduce
1. Start OpenFriday via `...` (e.g., `bash scripts/run_linux.sh` or `bridge.py`)
2. Trigger assistant via `...` (e.g., `Meta+Space` or wake word "Hey Friday")
3. Issue command or prompt: `...`
4. Observe failure.

### Expected Behavior
A clear and concise description of what you expected to happen.

### Actual Behavior & Error Traceback
```text
Paste relevant console logs, traceback, or journalctl/dmesg output here
```

### Additional Context
Add any other context about the problem here (e.g., audio sample rate, microphonic input devices, multi-monitor configuration, D-Bus status `busctl status org.friday.Assistant`).

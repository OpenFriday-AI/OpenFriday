# OpenFriday Installation, Permissions & Storage Guide

Complete reference for installing OpenFriday from source or native packages, configuring OS permissions with least privilege, inspecting storage paths, and troubleshooting common issues across **Linux**, **macOS**, and **Windows**.

---

## Requirements

- **OS:** Linux (Debian/Ubuntu/Pop!_OS/Mint, Fedora/RHEL/Rocky/AlmaLinux, Arch/Manjaro/EndeavourOS, openSUSE), macOS 12+ (Apple Silicon or Intel), or Windows 10/11 (x64)
- **Python (source install):** 3.10+
- **RAM:** 4–8 GB
- **Disk:** ~3 GB free (`.venv`, `llama-server`, and ~1.3 GB quantized `LFM3-Omni-2B` GGUF weights)
- **GPU (optional):** NVIDIA (CUDA), AMD/Intel (Vulkan), or Apple Silicon (Metal). CPU fallback uses AVX2 / AVX-VNNI / NEON.

> **Do not run source installers as root / Administrator.** Running `sudo bash scripts/install_linux.sh`, `sudo bash scripts/install_macos.sh`, or an elevated PowerShell session creates root/admin-owned `.venv`, shortcuts, and model caches that break normal desktop launches. Both POSIX installers refuse elevation by default, and the Windows script warns.

---

## Source Installation

### Linux

```bash
git clone https://github.com/OpenFriday-AI/OpenFriday.git
cd OpenFriday
bash scripts/install_linux.sh
bash scripts/run_linux.sh
```

Flags for `scripts/install_linux.sh`:

| Flag | Effect |
| :--- | :--- |
| `--setup-permissions` | Install scoped `/dev/uinput` `TAG+="uaccess"` udev rule + `modules-load.d` entry via `packaging/linux/setup_uinput.sh` |
| `--legacy-input-group` | Opt-in non-systemd fallback using `GROUP="input"` (only if `logind`/`uaccess` is unavailable) |
| `--skip-permissions` | Skip the Wayland `/dev/uinput` prompt |
| `--with-voice` | Retained flag (native streaming audio uses `llama-server /v1/realtime`; no Whisper needed) |
| `--with-extras` | Install optional extras (`openpyxl`, `evdev`) |
| `--skip-system-deps` | Skip `apt` / `dnf` / `pacman` / `zypper` system package installation |
| `--skip-llama` | Skip `llama-server` auto-provisioning |
| `--skip-models` | Skip automatic GGUF model download |
| `-y`, `--yes` | Answer yes to package manager prompts |
| `--allow-root` | Override the root safety guard (not recommended) |

What gets installed:
- System libraries for Qt6/OpenGL/XKB, PortAudio/PipeWire/PulseAudio, D-Bus, Vulkan, `xdg-desktop-portal`, and `bubblewrap`
- Isolated `.venv/` with `requirements.txt`
- `llama-server` binary (auto-detected CUDA / Vulkan / CPU)
- FreeDesktop launcher (`~/.local/share/applications/io.friday.assistant.desktop`), icon, and D-Bus session service (`org.friday.Assistant.service`)
- GGUF weights (~1.02 GB backbone + ~279 MB multimodal projector, SHA-256 verified and resumable)

> **Non-interactive / piped runs:** When stdin is not a TTY and neither `--setup-permissions` nor `--skip-permissions` is passed, `install_linux.sh` prints the exact follow-up command (`sudo bash packaging/linux/setup_uinput.sh`) instead of silently skipping.

### macOS (12+, Apple Silicon & Intel)

```bash
git clone https://github.com/OpenFriday-AI/OpenFriday.git
cd OpenFriday
bash scripts/install_macos.sh
bash scripts/run_macos.sh
```

Flags for `scripts/install_macos.sh`:

| Flag | Effect |
| :--- | :--- |
| `--with-voice` | Retained flag (native streaming audio uses `llama-server /v1/realtime`; no Whisper needed) |
| `--with-extras` | Install optional extras (`openpyxl`) |
| `--skip-brew` | Skip Homebrew installation (`portaudio`, `ffmpeg`, `cmake`, Python if needed) |
| `--skip-llama` | Skip `llama.cpp` / `llama-server` provisioning |
| `--skip-models` | Skip automatic GGUF model download |
| `--no-app-bundle` | Skip creating `~/Applications/OpenFriday.app` launcher |
| `--open-permissions` | Open *System Settings → Privacy & Security* panes for missing permissions |
| `--skip-permissions` | Skip running `check_permissions.py` at the end |

### Windows (10 / 11)

```powershell
git clone https://github.com/OpenFriday-AI/OpenFriday.git
cd OpenFriday
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
scripts\run_windows.bat
```

Flags for `scripts/install_windows.ps1`:

| Flag | Effect |
| :--- | :--- |
| `-WithVoice` | Retained flag (native streaming audio uses `llama-server /v1/realtime`; no Whisper needed) |
| `-WithExtras` | Install optional extras (`openpyxl`) |
| `-SkipLlama` | Skip `llama-server.exe` provisioning |
| `-SkipModels` | Skip automatic GGUF model download |
| `-NoShortcuts` | Skip creating Start Menu and Desktop `.lnk` shortcuts |
| `-OpenPermissions` | Open Windows Privacy Settings (`ms-settings:privacy-microphone`) if blocked |
| `-SkipPermissions` | Skip running `check_permissions.py` at the end |
| `-PythonPath <path>` | Explicit path to `python.exe` |

---

## Native Packages & Release Builds

| Format | Build / Spec Path | Notes |
| :--- | :--- | :--- |
| **Debian / Ubuntu (`.deb`)** | `packaging/debian/build_deb.sh` | Installs binary to `/opt/openfriday`, ships `/usr/lib/udev/rules.d/80-openfriday-uinput.rules`, `/usr/lib/modules-load.d/openfriday-uinput.conf`, `check_permissions.py`, `os_permissions.py`, and `setup_uinput.sh`; reloads udev & loads `uinput` in `postinst`. Recommends `xdg-desktop-portal`, `bubblewrap`. |
| **Fedora / RHEL (`.rpm`)** | `packaging/rpm/build_rpm.sh` | Mirrors `.deb` layout including udev rule, `modules-load.d`, `post` reload, and recommends `xdg-desktop-portal`, `bubblewrap`. |
| **Arch Linux (`PKGBUILD`)** | `packaging/arch/PKGBUILD` | Installs wheel, desktop assets, udev rule, `modules-load.d`, and `/usr/lib/openfriday/setup_uinput.sh`. |
| **macOS (`.dmg`)** | `packaging/macos/build_dmg.sh` | Bundles `OpenFriday.app` with canonical `Info.plist` (Mic, Screen Recording, Apple Events, Input Monitoring) and [`entitlements.plist`](../packaging/macos/entitlements.plist). Ad-hoc signs by default; honors `APPLE_SIGNING_IDENTITY` when set. |
| **Windows Setup (`.exe`)** | `packaging/windows/openfriday.iss` | Inno Setup 6 wizard (`PrivilegesRequired=lowest`, dual-mode Per-User default with optional All-Users dialog), embeds [`openfriday.manifest`](../packaging/windows/openfriday.manifest) (`asInvoker`, `uiAccess="false"`), bundles `check_permissions.py` & `os_permissions.py`, adds optional post-install permission check task and Start Menu shortcut. Honors `#ifdef SignToolCommand` when Authenticode signing is configured. |

All packaged builds are generated via `Interface/build_dist.py` (`Interface/friday.spec`) and `.github/workflows/release.yml`.

---

## Canonical Storage Paths

`friday_harness/paths.py` separates **read-only install folders** (`/opt/openfriday`, `/Applications/OpenFriday.app`, `C:\Program Files\OpenFriday`) from **writable per-user data**. Installed apps never try to write models, binaries, or logs into system install directories.

| Purpose | Linux | macOS | Windows |
| :--- | :--- | :--- | :--- |
| Config | `$XDG_CONFIG_HOME/friday` (`~/.config/friday`) | `~/Library/Application Support/OpenFriday` | `%APPDATA%\OpenFriday` |
| Models / `llama-server` / DB | `$XDG_DATA_HOME/friday` (`~/.local/share/friday`) | `~/Library/Application Support/OpenFriday` | `%LOCALAPPDATA%\OpenFriday` |
| State / runs | `$XDG_STATE_HOME/friday` (`~/.local/state/friday`) | `~/Library/Application Support/OpenFriday/state` | `%LOCALAPPDATA%\OpenFriday\state` |
| Logs | `$XDG_STATE_HOME/friday/logs` | `~/Library/Logs/OpenFriday` | `%LOCALAPPDATA%\OpenFriday\state\logs` |
| Cache | `$XDG_CACHE_HOME/friday` (`~/.cache/friday`) | `~/Library/Caches/OpenFriday` | `%LOCALAPPDATA%\OpenFriday\cache` |

Override locations at any time with:
- `OPENFRIDAY_MODELS_DIR` — custom GGUF weights directory
- `OPENFRIDAY_LLAMA_DIR` — custom `llama-server` binary directory
- `XDG_CONFIG_HOME` / `XDG_DATA_HOME` / `XDG_STATE_HOME` / `XDG_CACHE_HOME` — honored on all platforms (e.g., tests or portable installs)

> **Source checkouts:** When running from a writable Git checkout, weights stay in `models/LFM3-Omni-2B-GGUF/` and `llama-server` stays in `lfm3_inference_engines/bin/`. Existing legacy `~/.config/friday` and `~/.local/share/friday` folders on macOS are automatically preserved if present.

---

## Permissions & OS Integration

### Permission Doctor CLI & In-App UI

OpenFriday ships one stdlib-only permission engine (`friday_harness/os_permissions.py`) shared by installers, CLI, packaged binaries, and **Settings → Permissions** in the desktop UI:

```bash
python3 scripts/check_permissions.py                    # human-readable report
python3 scripts/check_permissions.py --json             # machine-readable JSON
python3 scripts/check_permissions.py --strict           # exit 1 if any warn/missing
python3 scripts/check_permissions.py --open-settings    # open OS Privacy panes (macOS/Windows)
python3 scripts/check_permissions.py --fix              # Linux: install /dev/uinput uaccess rule via pkexec/sudo
```

On packaged builds (no system Python required):

```bash
Friday --check-permissions [--json] [--open-settings] [--strict]
```

Inside the app, **Settings → Permissions** displays live status rows (`OK`, `Setup`, `Blocked`, `Info`) with **Open**, **Setup**, and **Re-check** actions. A dismissible banner appears on launch only when an actionable permission is missing or needs setup.

### Linux

- **Wayland input (`/dev/uinput`):** OpenFriday installs:
  - `/etc/udev/rules.d/80-openfriday-uinput.rules` (or `/usr/lib/udev/rules.d/` from packages) using `TAG+="uaccess"` so only the active local console user can open `/dev/uinput` — no `input` group needed (avoiding read access to raw `/dev/input/event*` keystroke devices) and no logout required on systemd distros.
  - `/etc/modules-load.d/openfriday-uinput.conf` (or `/usr/lib/modules-load.d/`) so `uinput` loads at boot.
- **Migrating from legacy `GROUP="input"` or setting up manually:**
  ```bash
  pkexec bash packaging/linux/setup_uinput.sh
  ```
- **Non-systemd fallback (Void, Devuan, Alpine):**
  ```bash
  sudo bash packaging/linux/setup_uinput.sh --legacy-input-group "$USER"
  # Log out and back in for group membership to apply.
  ```
- **Undo `/dev/uinput` setup:**
  ```bash
  sudo bash packaging/linux/setup_uinput.sh --uninstall
  ```
- **Wayland screen capture:** Uses `xdg-desktop-portal` plus a capture helper (`spectacle` on KDE Plasma, `grim` on Sway/Hyprland, or `gnome-screenshot` on GNOME). Temporary captures use isolated `TemporaryDirectory` folders (never hardcoded `/tmp/friday_*.png` paths).
- **GPU acceleration:** Checks R/W access to `/dev/dri/renderD*` (supports `uaccess` ACLs cleanly; only suggests `render`/`video` groups if denied).
- **Shell sandboxing:** Uses `bubblewrap` (`bwrap`) when installed.

### macOS

OpenFriday currently ships **ad-hoc signed** builds (no Apple Developer ID certificate yet). That affects two macOS behaviors:

1. **Gatekeeper quarantine on downloaded `.dmg`:** If macOS reports the app is damaged or from an unidentified developer:
   ```bash
   xattr -dr com.apple.quarantine /Applications/OpenFriday.app
   ```
2. **TCC permissions reset after updates:** Ad-hoc signing changes the CDHash on each release, so macOS may require re-toggling **Accessibility**, **Screen Recording**, **Input Monitoring**, and **Microphone** under *System Settings → Privacy & Security* after upgrading.
3. **Source launcher attribution:** `scripts/install_macos.sh` generates a shell-wrapper `~/Applications/OpenFriday.app` that execs `.venv/bin/python3`. macOS often attributes TCC grants to Terminal/iTerm2 or Python instead of the wrapper app. Use the packaged `.dmg` bundle (`OpenFriday.app`) for clean app-level attribution.

### Windows 10 / 11

- **Least privilege (`asInvoker`, `uiAccess="false"`):** Runs cleanly as a standard user with no UAC prompt. Unsigned executables **cannot** use `uiAccess="true"` (Windows refuses to launch them), so input into elevated (Administrator) windows is blocked by Windows UIPI. Normal desktop windows work as expected.
- **Per-user vs All-Users wizard installs:** Even if you pick *All Users* (`C:\Program Files\OpenFriday`) in the Inno Setup wizard, runtime downloads (`models/`, `llama-server.exe`) and logs go to `%LOCALAPPDATA%\OpenFriday` so standard users never hit `PermissionError`.
- **Microphone Privacy:** Checked directly against `HKCU\Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone` (and `\NonPackaged`). Open directly with:
  ```powershell
  python scripts\check_permissions.py --open-settings
  ```
- **Visual C++ Runtime:** Both PyQt6 and `llama-server.exe` require `vcruntime140.dll` and `msvcp140.dll`. If missing:
  ```powershell
  winget install Microsoft.VCRedist.2015+.x64
  ```

---

## Troubleshooting

- **Interrupted model or `llama-server` download:** Both `scripts/download_models.py` and `scripts/install_llama_cpp.py` are idempotent and resumable. Inspect first with `--dry-run`, then re-run to resume.
- **Wayland mouse/keyboard actions do nothing:** Check `python3 scripts/check_permissions.py` (or check logs for `FridayMouse` / `FridayKeyboard` warnings naming `/dev/uinput`). Run `pkexec bash packaging/linux/setup_uinput.sh`.
- **Microphone unavailable:** Confirm your active OS input device, verify OS mic permissions via `check_permissions.py`, and run `python3 bridge.py --diagnostics`.
- **Runtime logs:** Written to the canonical log directory above (Linux default `~/.local/state/friday/logs/friday.log`) and stderr/journald. Set `FRIDAY_LOG_LEVEL=DEBUG` for verbose output.

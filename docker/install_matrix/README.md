# OpenFriday — Multi-OS Container Install & GUI Verification Matrix

Clean-room containerized environments to test OpenFriday's installation scripts, `check_permissions.py --json`, and visually verify the PyQt6 desktop GUI (no crashes, crisp rendering) across **Debian**, **Ubuntu**, **Fedora**, **Arch Linux**, **macOS (`dockurr/macos`)**, and **Windows (`dockurr/windows`)**.

---

## Prerequisites

1. **Start Docker daemon** (your user is already in the `docker` group):
   ```bash
   sudo systemctl start docker
   ```
2. **KVM (`/dev/kvm`)** is required only for `macos` and `windows` containers (already available on this host).

---

## 1. Linux Distro Matrix (Debian, Ubuntu, Fedora, Arch)

### Automated Clean-Room Install + GUI Screenshot & Crash Check (All 4 Distros)
Runs `scripts/install_linux.sh -y --skip-models --skip-llama` inside each distro, verifies imports and FreeDesktop `.desktop`/icon/D-Bus registration, boots `Xvfb`, launches the real `DesktopAssistantWindow`, verifies it stays alive without crashing, and saves a PNG screenshot to `docker/install_matrix/artifacts/<distro>/openfriday_<distro>.png`:

```bash
bash docker/install_matrix/run_matrix.sh linux
# Or test a single distro:
bash docker/install_matrix/run_matrix.sh linux fedora
```

### Interactive Live GUI Shared to Your Host Desktop
Passes through your host X11/Wayland display + `/dev/dri` so the OpenFriday window from inside the clean-room container appears directly on your desktop:

```bash
bash docker/install_matrix/run_matrix.sh gui debian
bash docker/install_matrix/run_matrix.sh gui ubuntu
bash docker/install_matrix/run_matrix.sh gui fedora
bash docker/install_matrix/run_matrix.sh gui arch
```

---

## 2. macOS Container (`dockurr/macos`)

Starts a KVM-accelerated macOS VM with a built-in browser GUI (`http://localhost:8006`) and VNC (`localhost:5900`):

```bash
bash docker/install_matrix/run_matrix.sh macos
```

- Configurable via env vars: `MACOS_VERSION=14` (`13`/`14`/`15`), `MACOS_RAM=8G`, `MACOS_CPUS=4`, `MACOS_DISK=64G`.
- Inside macOS Terminal, run `bash scripts/install_macos.sh --skip-models` and `bash scripts/run_macos.sh`.

---

## 3. Windows Container (`dockurr/windows`)

Starts a KVM-accelerated Windows 11 VM with a built-in browser GUI (`http://localhost:8007`) and RDP (`localhost:3389`):

```bash
bash docker/install_matrix/run_matrix.sh windows
```

- Configurable via env vars: `WINDOWS_VERSION=11` (`10`/`11`), `WINDOWS_RAM=8G`, `WINDOWS_CPUS=4`, `WINDOWS_DISK=64G`.
- This repository is mounted automatically inside Windows at `\\host.lan\Data`.
- Copy to `C:\OpenFriday` and run:
  ```powershell
  powershell -ExecutionPolicy Bypass -File C:\OpenFriday\scripts\install_windows.ps1 -SkipModels
  C:\OpenFriday\scripts\run_windows.bat
  ```

---

## Stop All Containers

```bash
bash docker/install_matrix/run_matrix.sh down
```

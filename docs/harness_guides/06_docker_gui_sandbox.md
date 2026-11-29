# Guide 06: Docker GUI Desktop Sandbox (Full AI Testing Environment)

> **Purpose:** Give AI agents and `friday_harness` **full, unrestricted GUI + shell + Firefox + AT-SPI2 + virtual audio access** inside an isolated Docker container while keeping the host desktop untouched and keeping `LFM3-Omni-2B` GPU inference fast on the host.
> **Files:**
> - `docker/Dockerfile.sandbox`
> - `docker/entrypoint.sh`
> - `docker/docker-compose.yml`
> - `docker/sandbox.sh`

---

## 1. What Is Installed in the Sandbox

The container (`jarvis-sandbox`, built on `debian:bookworm-slim` to avoid Ubuntu Firefox Snap issues) provides:

| Layer | Components |
|---|---|
| Virtual Display & WM | `Xvfb :99` (`1280x720x24`), `openbox`, `xdotool`, `wmctrl`, `scrot`, `xclip`, `xsel` |
| Live Host Viewing | `x11vnc` (`:5900`, container-local) + `noVNC` (`http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale`) |
| Accessibility (Guide 02) | `dbus-daemon`, `at-spi2-core`, `python3-pyatspi`, `GTK_MODULES=gail:atk-bridge`, `QT_ACCESSIBILITY=1` |
| OCR (Guide 02 SoM) | `tesseract-ocr` (`eng` + `spa`) + `pytesseract` |
| Virtual Audio & Media | `pulseaudio` with `module-null-sink` (`friday_virtual_out`), `playerctl`, `mpv`, `ffmpeg` |
| Browser & Dev Tools | Native `firefox-esr` (symlinked as `firefox`), `git`, `curl`, `wget`, `sudo` (passwordless inside container) |
| Python Runtime | `/opt/sandbox-venv` (`--system-site-packages` so `pyatspi` works) with `Pillow`, `pyautogui`, `pywinctl`, `mss`, `PyQt6`, `pytest`, `openpyxl`, `requests` |

---

## 2. Quickstart Workflow for AI Agents

### Step 1: Ensure Host `llama-server` Listens for Container Requests
Keep `LFM3-Omni-2B` running on the host (with full Intel Arc Vulkan / GPU acceleration) bound so the Docker bridge can reach port `18089`:
```bash
./lfm3_inference_engines/bin/llama-server \
  -m models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf \
  --mmproj models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf \
  --host 0.0.0.0 --port 18089 -ngl 99
```

### Step 2: Start & Verify the Sandbox
```bash
./docker/sandbox.sh up
./docker/sandbox.sh status
```
- The user can watch live at: `http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale`
- The host repo is mounted at `/workspace` inside the container.

### Step 3: Run Tests or Live Probes Inside the Sandbox
Use `./docker/sandbox.sh exec <cmd...>` so `DISPLAY=:99`, `DBUS_SESSION_BUS_ADDRESS`, `XDG_RUNTIME_DIR`, and `/opt/sandbox-venv/bin` are automatically sourced:

```bash
# Run the full pytest suite inside the virtual X11 desktop
./docker/sandbox.sh exec python -m pytest -q tests/

# Launch Firefox to a URL on the virtual desktop
./docker/sandbox.sh firefox https://example.com

# Run the 20-task live evaluation suite against the host's llama-server
./docker/sandbox.sh exec python scripts/verify_20_daily_tasks.py \
  --endpoint http://host.docker.internal:18089 \
  --real-desktop

# Capture a screenshot from the virtual desktop for inspection
./docker/sandbox.sh exec scrot /tmp/sandbox_screen.png
```

### Step 4: Reset Between Dirty Runs
Because the container is ephemeral, reset it cleanly at any time:
```bash
./docker/sandbox.sh reset
```
Note: `/workspace` is bind-mounted to the host repo, so test artifacts should be written to `/tmp/...` or `logs/...` (never mutate tracked source files unless intentionally developing).

---

## 3. Agent Rules When Using the Sandbox

1. **Always use `./docker/sandbox.sh exec ...`** (or `source /tmp/friday_sandbox.env`) so GUI apps and `pyatspi` attach to the same X11 display and session D-Bus.
2. **Never run destructive commands inside `/workspace`** (it is bind-mounted to the host repo!). For destructive filesystem or package-install tests, operate inside `/tmp/` or `/home/friday/`.
3. **Keep `noVNC` bound to `127.0.0.1:6080`** (already configured in `docker/docker-compose.yml`) so the virtual desktop is never exposed to the LAN.
4. **Verify AT-SPI2 before testing Guide 02:**
   ```bash
   ./docker/sandbox.sh exec python -c "import pyatspi; print('Desktop apps:', pyatspi.Registry.getDesktop(0).childCount)"
   ```

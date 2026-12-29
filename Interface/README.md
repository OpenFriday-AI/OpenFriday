# FRIDAY.AI Desktop Interface

FRIDAY.AI is a native Qt sidebar for the local assistant. The layout follows [the approved HTML reference](FRIDAY.AI-desktop-reference.html). The launcher uses the same agent harness for desktop actions, progress, and confirmation decisions.

## Run the assistant

Start in the repository root using the project's Python environment.

```bash
bash Interface/run.sh
```

On Linux, refresh an older application-menu entry with `bash Interface/run.sh --install-launcher`.
Choose one of the four synth waves under Settings → Appearance or from the sidebar's right-click menu. When starting a new instance, you can also use `--wave 1` through `--wave 4`.

The launcher also accepts `--query-input`, `--listen`, `--toggle`, `--wave 1..4`, and `--check-permissions` (`--json`, `--open-settings`, `--strict`) to inspect OS permissions without starting the GUI. On Wayland with XWayland available, Qt uses XWayland for explicit right-edge placement. Other Wayland desktops can place the window according to their compositor rules.

| Control | Action |
| --- | --- |
| Enter / Shift+Enter | Send the draft / insert a newline |
| Ctrl+K | Focus the composer |
| New conversation / History | Start a thread or reopen a recent conversation |
| Microphone / welcome orb | Record locally and place the transcription in the composer |
| Screen | Allow a desktop snapshot and screen tools for the next submission on a supported capture backend |
| Settings | Theme, synth wave, visual cues, live OS **System Permissions** (`Open` / `Setup` / `Re-check`), privacy |
| Close / tray or launcher | Hide the sidebar and restore the conversation |

Right-click the sidebar for window controls, including floating mode and collapsing to a pill. Switch to **Friday Mode** from the header for a detached, hands-free floating synth-wave orb with live screen perception, anchored non-flickering OLED answer bubbles, auto-hiding HUD target highlights, and continuous listening that automatically re-arms after replies or silence until you explicitly pause. The menu also controls spoken replies and their language when a system speech engine is available. Long-running local tasks can pause at the next checkpoint, resume, or stop. When a tool requires approval, the inline card shows the proposed action and arguments.

## Local data

Recent visible conversation turns and outcomes are saved locally via `friday_harness/paths.py` (Linux default `~/.local/state/friday/conversations.json`, macOS `~/Library/Application Support/OpenFriday/state/conversations.json`, Windows `%LOCALAPPDATA%\OpenFriday\state\conversations.json`), and rotating runtime logs are written to the canonical logs directory (Linux default `~/.local/state/friday/logs/friday.log`, macOS `~/Library/Logs/OpenFriday/friday.log`). See [docs/INSTALL.md](../docs/INSTALL.md#canonical-storage-paths) for the full path table. The history file excludes raw tool traces, screen images, and selected attachment paths. In Docked Mode, screen sharing is enabled per submission (or via always-on screen context); in Friday Mode, live screen frames are captured per tick in volatile RAM only. Attachments are read locally in a worker. Images require a vision-capable local model. PDF text extraction requires Poppler's `pdftotext`.

## Implementation

- `friday_ui/ui/desktop_view.py`, `desktop_components.py`, `desktop_theme.py`, `friday_mode.py`, and `action_hud.py` implement the native Docked sidebar, Detached Friday Mode orb/pill, and click-through HUD overlay.
- `friday_ui/ui/desktop_window.py` owns conversations, binds the view to the shared task controller, and manages the window lifecycle.
- `friday_ui/core/workers.py`, `execution_control.py`, and `request_context.py` handle local inference, tools, media, and cooperative execution control.
- `friday_ui/core/dbus_service.py` and `friday_ui/ui/tray.py` provide desktop activation and background controls.

Run the interface and harness checks from the repository root.

```bash
QT_QPA_PLATFORM=offscreen FRIDAY_HEADLESS=1 python -m pytest tests Interface/tests
```

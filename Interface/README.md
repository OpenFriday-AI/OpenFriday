# FRIDAY.AI Desktop Interface

FRIDAY.AI is a native Qt sidebar for the local assistant. The layout follows [the approved HTML reference](FRIDAY.AI-desktop-reference.html). The launcher uses the same agent harness for desktop actions, progress, and confirmation decisions.

## Run the assistant

Start in the repository root using the project's Python environment.

```bash
bash Interface/run.sh
```

On Linux, refresh an older application-menu entry with `bash Interface/run.sh --install-launcher`.
Choose one of the four synth waves under Settings → Appearance or from the sidebar's right-click menu. When starting a new instance, you can also use `--wave 1` through `--wave 4`.

The launcher also accepts `--query-input`, `--listen`, `--toggle`, and `--wave 1..4`. On Wayland with XWayland available, Qt uses XWayland for explicit right-edge placement. Other Wayland desktops can place the window according to their compositor rules.

| Control | Action |
| --- | --- |
| Enter / Shift+Enter | Send the draft / insert a newline |
| Ctrl+K | Focus the composer |
| New conversation / History | Start a thread or reopen a recent conversation |
| Microphone / welcome orb | Record locally and place the transcription in the composer |
| Screen | Allow a desktop snapshot and screen tools for the next submission on a supported capture backend |
| Settings | Change the theme, target highlights, and reduced motion |
| Close / tray or launcher | Hide the sidebar and restore the conversation |

Right-click the sidebar for window controls, including floating mode and collapsing to a pill. The pill retains the four existing wave styles. The menu also controls spoken replies and their language when a system speech engine is available. Long-running local tasks can pause at the next checkpoint, resume, or stop. When a tool requires approval, the inline card shows the proposed action and arguments.

## Local data

Recent visible conversation turns and outcomes are saved locally in `$XDG_STATE_HOME/friday/conversations.json` (default `~/.local/state/friday/conversations.json`). The history file excludes raw tool traces, screen images, and selected attachment paths. Screen sharing is enabled for one submission at a time. Attachments are read locally in a worker. Images require a vision-capable local model. PDF text extraction requires Poppler's `pdftotext`.

## Implementation

- `friday_ui/ui/desktop_view.py`, `desktop_components.py`, and `desktop_theme.py` implement the native view and visual states.
- `friday_ui/ui/desktop_window.py` owns conversations, binds the view to the shared task controller, and manages the window lifecycle.
- `friday_ui/core/workers.py`, `execution_control.py`, and `request_context.py` handle local inference, tools, media, and cooperative execution control.
- `friday_ui/core/dbus_service.py` and `friday_ui/ui/tray.py` provide desktop activation and background controls.

Run the interface and harness checks from the repository root.

```bash
QT_QPA_PLATFORM=offscreen FRIDAY_HEADLESS=1 python -m pytest tests Interface/tests
```

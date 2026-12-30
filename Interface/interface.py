#!/usr/bin/env python3
"""
Friday AI Assistant Interface
=============================
Desktop AI assistant interface:
- Right-docked glassmorphic sidebar & collapse-to-orb pill
- Compositor window dragging via startSystemMove()
- Asynchronous QThread worker architecture for audio and inference
- Single-instance IPC service & global shortcut activation
- System Tray background persistence
- Dynamic dark/light theme contrast adaptation
"""

import argparse
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from PyQt6.QtCore import QLibraryInfo, Qt, QThread
    from PyQt6.QtGui import QGuiApplication, QIcon
    from PyQt6.QtWidgets import QApplication
    QT_BINDING = "PyQt6"
except ImportError:
    try:
        from PySide6.QtCore import QLibraryInfo, Qt, QThread
        from PySide6.QtGui import QGuiApplication, QIcon
        from PySide6.QtWidgets import QApplication
        QT_BINDING = "PySide6"
    except ImportError:
        QT_BINDING = None


def parse_args():
    parser = argparse.ArgumentParser(description="Friday AI Desktop Assistant")
    parser.add_argument("--listen", action="store_true", help="Launch directly in Listening mode")
    parser.add_argument("--query-input", action="store_true", help="Launch with command input focused")
    parser.add_argument("--toggle", action="store_true", help="Toggle visibility of existing running instance")
    parser.add_argument("--dbus-activated", action="store_true", help="Activated via D-Bus session bus")
    parser.add_argument(
        "--check-permissions",
        action="store_true",
        help="Run cross-platform OS permission diagnostics and exit without launching the UI",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output (with --check-permissions)")
    parser.add_argument(
        "--open-settings",
        action="store_true",
        help="Open OS Privacy & Security panes for actionable checks (with --check-permissions)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any permission check is warn/missing (with --check-permissions)",
    )
    parser.add_argument(
        "--wave",
        "--wave-style",
        type=int,
        default=None,
        choices=[1, 2, 3, 4],
        dest="wave",
        help="Synth wave: 1 (Obsidian), 2 (Nebula), 3 (Arctic), 4 (Champagne)",
    )
    return parser.parse_args()


def _prefer_positionable_dock() -> None:
    """Use the XWayland Qt plugin where the host supports explicit window placement."""
    if (
        sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY")
        and os.environ.get("DISPLAY") and "QT_QPA_PLATFORM" not in os.environ
        and not any(arg == "-platform" or arg.startswith("-platform=") for arg in sys.argv)
    ):
        plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
        if (plugins / "platforms" / "libqxcb.so").is_file():
            os.environ["QT_QPA_PLATFORM"] = "xcb;wayland"


def _activate_existing(args) -> bool:
    """Reuse a resident assistant on systems with or without D-Bus."""
    if QT_BINDING == "PyQt6":
        from PyQt6.QtNetwork import QLocalSocket
    else:
        from PySide6.QtNetwork import QLocalSocket

    socket = QLocalSocket()
    socket.connectToServer("friday_assistant_ipc")
    if not socket.waitForConnected(100):
        return False

    command = b"SHOW\n"
    if args.toggle:
        command = b"TOGGLE\n"
    elif args.listen:
        command = b"LISTEN\n"
    elif args.query_input:
        command = b"QUERY_INPUT\n"
    socket.write(command)
    socket.flush()
    if socket.bytesToWrite() > 0:
        socket.waitForBytesWritten(100)
    socket.disconnectFromServer()
    return True


def _configure_logging() -> None:
    """Configure runtime logging to stderr (captured by journald) and optional rotating state log."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return
    level_name = str(os.environ.get("FRIDAY_LOG_LEVEL") or "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root_logger.setLevel(level)
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(fmt)
    root_logger.addHandler(stderr_handler)

    try:
        from friday_ui.core.xdg import XDGPaths

        log_path = XDGPaths.log_file()
        file_handler = RotatingFileHandler(
            str(log_path),
            maxBytes=5 * 1024 * 1024,
            backupCount=2,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root_logger.addHandler(file_handler)
    except Exception:
        pass


def main():
    args = parse_args()
    if args.check_permissions:
        from friday_harness.os_permissions import main as perm_main

        perm_argv = []
        if args.json:
            perm_argv.append("--json")
        if args.open_settings:
            perm_argv.append("--open-settings")
        if args.strict:
            perm_argv.append("--strict")
        sys.exit(perm_main(perm_argv))
    _configure_logging()

    if QT_BINDING is None:
        print("\n" + "=" * 60)
        print(" [!] Missing Qt Python Binding: PyQt6 or PySide6 is required.")
        print("     Install with:")
        print("         pip install PyQt6")
        print("         # or:")
        print("         pip install PySide6")
        print("=" * 60 + "\n")
        sys.exit(1)

    QGuiApplication.setDesktopFileName("io.friday.assistant")
    QApplication.setApplicationName("Friday Assistant")
    QApplication.setOrganizationName("Friday")
    QApplication.setOrganizationDomain("io.friday")

    if hasattr(QApplication, "setHighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    _prefer_positionable_dock()
    app = QApplication(sys.argv)
    if _activate_existing(args):
        return

    from friday_ui.core.dbus_service import setup_dbus_service
    from friday_ui.core.state import AssistantState
    from friday_ui.core.workers import AudioCaptureWorker
    from friday_ui.ui.desktop_window import DesktopAssistantWindow
    from friday_ui.ui.tray import FridayTrayIcon

    runtime_thread = None
    runtime_bridge = None

    window = DesktopAssistantWindow()

    # 0. Shared persistent runtime bridge (sole production engine for Screen Mode & Friday Mode)
    from friday_ui.core.runtime_bridge import RuntimeBridge
    from friday_harness.runtime.service import FridayRuntimeService

    runtime_service = FridayRuntimeService(
        project_root=PROJECT_ROOT,
        telemetry_collector=getattr(window, "_telemetry_collector", None),
        telemetry_client=getattr(window, "_telemetry_client", None),
        excluded_apps=getattr(window.config, "excluded_apps", ()),
    )
    runtime_bridge = RuntimeBridge(service=runtime_service)
    runtime_thread = QThread()
    runtime_bridge.moveToThread(runtime_thread)
    runtime_thread.started.connect(runtime_bridge.start)
    window.set_runtime_bridge(runtime_bridge)
    runtime_thread.start()

    # 1. Setup D-Bus Single Instance & Global IPC
    existing_method = "Show"
    if args.toggle:
        existing_method = "Toggle"
    elif args.listen:
        existing_method = "TriggerListening"
    elif args.query_input:
        existing_method = "QueryInput"
    is_primary = setup_dbus_service(window, existing_method=existing_method)
    if not is_primary:
        sys.exit(0)

    # 2. Setup System Tray Icon with SVG asset
    icon_path = SCRIPT_DIR / "data" / "icons" / "io.friday.assistant.svg"
    app_icon = QIcon(str(icon_path)) if icon_path.is_file() else QIcon()
    app.setWindowIcon(app_icon)

    tray = FridayTrayIcon(window, app_icon, parent=app)
    tray.show()

    # 3. Dedicated Background Audio Worker Thread
    audio_thread = QThread(window)
    audio_worker = AudioCaptureWorker()
    audio_worker.moveToThread(audio_thread)
    audio_worker.speech_detected.connect(window.on_speech_detected)
    audio_worker.speech_ended.connect(window.on_speech_ended)
    audio_worker.amplitude_ready.connect(window.on_audio_amplitude)
    audio_worker.transcription_ready.connect(window.receive_transcription)
    audio_worker.listening_timeout.connect(window.on_listening_timeout)
    audio_worker.capture_error.connect(window.on_capture_error)
    window.set_audio_worker(audio_worker)
    audio_thread.started.connect(audio_worker.start_capture)
    audio_thread.start()

    def shut_down():
        audio_worker.stop_capture()
        audio_thread.quit()
        window.shutdown_workers()
        audio_thread.wait()
        if runtime_thread is not None:
            runtime_thread.quit()
            runtime_thread.wait(2000)

    app.aboutToQuit.connect(shut_down)

    # 4. Handle explicit CLI overrides (persisted ConfigManager settings otherwise apply)
    if args.wave is not None:
        window.set_wave_style(args.wave)

    window.present()
    if args.listen:
        window.set_state(AssistantState.LISTENING)
    elif args.query_input:
        window.focus_input()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()

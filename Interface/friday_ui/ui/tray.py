"""
System Tray & StatusNotifierItem for Friday AI Assistant
Maintains background persistence and fast access from panel/dock.
"""

try:
    from PyQt6.QtWidgets import QSystemTrayIcon, QMenu, QApplication
    from PyQt6.QtGui import QIcon, QAction
except ImportError:
    from PySide6.QtWidgets import QSystemTrayIcon, QMenu, QApplication
    from PySide6.QtGui import QIcon, QAction

from ..core.state import AssistantState


class FridayTrayIcon(QSystemTrayIcon):
    def __init__(self, assistant_window, icon: QIcon, parent=None):
        super().__init__(icon, parent)
        self.window = assistant_window

        # Prevent process exit when floating card is hidden
        QApplication.setQuitOnLastWindowClosed(False)

        # Context Menu
        self.menu = QMenu()
        self.toggle_action = QAction("Mostrar Friday (Meta+Espacio)", self)
        self.toggle_action.triggered.connect(self.toggle_window)

        self.mic_action = QAction("Escuchar ahora", self)
        self.mic_action.triggered.connect(self.trigger_listening)

        self.quit_action = QAction("Salir de Friday", self)
        self.quit_action.triggered.connect(QApplication.quit)

        self.menu.addAction(self.toggle_action)
        self.menu.addAction(self.mic_action)
        self.menu.addSeparator()
        self.menu.addAction(self.quit_action)
        self.setContextMenu(self.menu)

        # Left-click single tap toggles card
        self.activated.connect(self.on_tray_activated)

    def on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.toggle_window()

    def trigger_listening(self):
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()
        self.window.set_state(AssistantState.LISTENING)
        self.toggle_action.setText("Ocultar Friday")

    def toggle_window(self):
        if self.window.isVisible():
            self.window.hide()
            self.toggle_action.setText("Mostrar Friday (Meta+Espacio)")
        else:
            self.window.show()
            self.window.raise_()
            self.window.activateWindow()
            self.toggle_action.setText("Ocultar Friday")

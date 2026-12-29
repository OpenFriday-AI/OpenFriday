"""Native Friday desktop sidebar.

The controller owns conversation history, drafts per conversation, attachments,
preferences, screen permissions and agent execution. The view renders snapshots
and emits user intent. No operating system or worker actions originate here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

try:
    from PyQt6.QtCore import QEvent, QPoint, Qt, QTimer, pyqtSignal
    from PyQt6.QtGui import QKeySequence, QPalette, QResizeEvent, QShortcut
    from PyQt6.QtWidgets import (
        QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
        QSizePolicy, QStackedWidget, QTextEdit, QWidget,
    )
except ImportError:
    from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, Signal as pyqtSignal
    from PySide6.QtGui import QKeySequence, QPalette, QResizeEvent, QShortcut
    from PySide6.QtWidgets import (
        QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
        QSizePolicy, QStackedWidget, QTextEdit, QWidget,
    )

from .acoustic_wave import AcousticWave
from .desktop_components import (
    ApprovalView as ApprovalView,
    AssistantTurn,
    DraftEdit,
    ElidedLabel,
    FocusVisibleTracker,
    Glyph,
    HistoryEntry as HistoryEntry,
    HistoryRow,
    IconButton,
    MessageView as MessageView,
    ScreenPillButton,
    SelectableText,
    StepView as StepView,
    TaskCard,
    TaskView as TaskView,
    TimelineSelectionManager,
    Toggle,
    UserTurn,
    WaveSelector,
    action_button,
    clear_layout,
    column,
    label,
    refresh_style,
    row,
)
from .desktop_theme import PALETTES, color, stylesheet


class _DesktopScroll(QScrollArea):
    def __init__(self, page: QWidget) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidget(page)
        viewport = self.viewport()
        viewport.setObjectName("desktopViewport")
        viewport.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._scroll_pending = False
        self._stick_to_bottom = False
        scrollbar = self.verticalScrollBar()
        scrollbar.rangeChanged.connect(self._restore_bottom)
        scrollbar.valueChanged.connect(self._update_scroll_anchor)

    def scroll_to_bottom(self) -> None:
        self._stick_to_bottom = True
        self._restore_bottom()

    def _restore_bottom(self, *_range: int) -> None:
        # Wrapped messages can change the scroll extent after the first layout pass.
        if self._stick_to_bottom and not self._scroll_pending:
            self._scroll_pending = True
            QTimer.singleShot(0, self._finish_scroll)

    def _update_scroll_anchor(self, value: int) -> None:
        self._stick_to_bottom = self.verticalScrollBar().maximum() - value <= 32

    def _finish_scroll(self) -> None:
        self._scroll_pending = False
        if self._stick_to_bottom:
            scrollbar = self.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())


class _DismissLayer(QWidget):
    clicked = pyqtSignal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.childAt(event.pos()) is None:
            self.clicked.emit()
            event.accept()
        else:
            super().mousePressEvent(event)


class DesktopView(QWidget):
    """Expanded desktop sidebar.

    Controller-facing signals carry raw user intent. Submitted drafts and selected
    files stay in place until the controller accepts the submission. The screen
    switch requests a permission change and can be synchronized back using
    set_preferences. DesktopView owns only presentation states such as an open
    drawer, scroll position and expanded task details.
    """

    SIDEBAR_WIDTH = 428
    MIN_ATTACHMENT_HEIGHT = 32
    TIMELINE_HEADROOM = 16
    MIN_ZOOM = 0.75
    MAX_ZOOM = 1.75
    ZOOM_STEP = 0.10

    new_requested = pyqtSignal()
    history_requested = pyqtSignal()
    close_requested = pyqtSignal()
    voice_requested = pyqtSignal()
    attachment_requested = pyqtSignal()
    attachment_removed = pyqtSignal(str)
    screen_changed = pyqtSignal(bool)
    submitted = pyqtSignal(str)
    stop_requested = pyqtSignal()
    suggestion_requested = pyqtSignal(str)
    conversation_requested = pyqtSignal(str)
    conversation_delete_requested = pyqtSignal(str)
    back_requested = pyqtSignal()
    setting_changed = pyqtSignal(str, object)
    screen_permission_check_requested = pyqtSignal()
    permissions_refresh_requested = pyqtSignal()
    permission_action_requested = pyqtSignal(str, str)  # (action_kind, target)
    permissions_banner_dismissed = pyqtSignal()
    open_logs_folder_requested = pyqtSignal()
    task_action = pyqtSignal(str, str)
    approval_decided = pyqtSignal(str, bool)
    friday_mode_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None, *, wave: AcousticWave | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("fridayDesktop")
        self.setAccessibleName("Friday")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._focus_visible_tracker = FocusVisibleTracker(self)
        self._theme = "dark"
        self._zoom_factor = 1.0
        self._reduced_motion = False
        self._attachments: tuple[str, ...] = ()
        self._submission_available = True
        self._turns: list[tuple[str, AssistantTurn | UserTurn]] = []
        self._task_cards: dict[str, TaskCard] = {}
        self._standalone_task = QWidget()
        self._standalone_task_layout = column(self._standalone_task, (2, 0, 2, 0))
        self._standalone_task.hide()
        self._history: tuple[HistoryEntry, ...] | None = None
        self._settings_focus: QWidget | None = None

        wave = wave if wave is not None else AcousticWave()
        layout = column(self, (1, 0, 0, 0))
        self._content = QWidget()
        surface = column(self._content, (0, 0, 0, 0))
        layout.addWidget(self._content)
        surface.addWidget(self._build_header())
        surface.addWidget(self._build_titlebar())
        self._permissions_banner = self._build_permissions_banner()
        surface.addWidget(self._permissions_banner)

        self._pages = QStackedWidget()
        surface.addWidget(self._pages, 1)
        self._welcome = self._build_welcome()
        self._timeline = self._build_timeline()
        self._history_page = self._build_history()
        for page in (self._welcome, self._timeline, self._history_page):
            self._pages.addWidget(page)
        self._footer = self._build_footer()
        surface.addWidget(self._footer)
        self._screen_popover = self._build_screen_popover()
        self._settings_layer = self._build_settings(wave)
        self._toast = label(size=11, wrap=True)
        self._toast.setParent(self)
        self._toast.setObjectName("toast")
        self._toast.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toast.setContentsMargins(12, 8, 12, 8)
        self._toast.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._toast.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._toast.hide)

        self._selection_manager = TimelineSelectionManager(self._timeline)
        for target_vp in (
            self._welcome.viewport(),
            self._timeline.viewport(),
            self._history_page.viewport(),
            self.input.viewport(),
        ):
            target_vp.installEventFilter(self)

        for seq, handler in (
            ("Ctrl+K", self.focus_input),
            ("Ctrl+L", self.focus_input),
            ("Ctrl+N", self.new_requested.emit),
            ("Ctrl++", self.zoom_in),
            ("Ctrl+=", self.zoom_in),
            ("Ctrl+Shift+=", self.zoom_in),
            ("Ctrl+-", self.zoom_out),
            ("Ctrl+0", self.reset_zoom),
        ):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(handler)

        self._dismiss_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._dismiss_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._dismiss_shortcut.activated.connect(self.dismiss_overlay)
        self._dismiss_shortcut.setEnabled(False)

        self.set_theme("dark")
        self.show_welcome()
        self.set_footer_status(self.tr("Local assistant"))
        self._sync_send_button()
        self._base_height = self.minimumSizeHint().height()
        self.setMinimumHeight(self._base_height + self.MIN_ATTACHMENT_HEIGHT)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _build_header(self) -> QWidget:
        header = QWidget()
        self._header_bar = header
        header.setObjectName("desktopHeader")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        header.setFixedHeight(52)
        layout = row(header, (10, 0, 10, 0))
        self._friday_mode_button = IconButton(
            "friday_mode",
            self.tr("Open Friday Mode"),
            role="headerButton",
            glyph_size=20,
        )
        self._friday_mode_button.setObjectName("fridayModeToggleBtn")
        self._friday_mode_button.setFixedSize(34, 34)
        self._friday_mode_button.clicked.connect(self.friday_mode_requested)
        layout.addWidget(self._friday_mode_button, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addStretch(1)
        actions = QWidget()
        actions_layout = row(actions, (0, 0, 0, 0), 3)
        self._new_button = IconButton("plus", self.tr("New conversation"), role="headerButton")
        self._new_button.clicked.connect(self.new_requested)
        self._history_button = IconButton(
            "clock", self.tr("Conversation history"), role="headerButton", active_tone="text"
        )
        self._history_button.setCheckable(True)
        self._history_button.clicked.connect(self.history_requested)
        self._settings_button = IconButton("settings", self.tr("Settings"), role="headerButton")
        self._settings_button.clicked.connect(self.open_settings)
        close = IconButton("x", self.tr("Close assistant"), role="closeButton")
        close.clicked.connect(self.close_requested)
        for button in (
            self._new_button,
            self._history_button,
            self._settings_button,
            close,
        ):
            button.setFixedSize(34, 34)
            actions_layout.addWidget(button)
        layout.addWidget(actions)
        return header

    def _build_titlebar(self) -> QWidget:
        title = QWidget()
        self._titlebar = title
        title.setObjectName("titleBar")
        layout = row(title, (20, 10, 20, 4), 10)
        headings = QWidget()
        heading_layout = column(headings, (0, 0, 0, 0), 2)
        self._page_title = ElidedLabel(size=14, weight=600)
        self._page_subtitle = ElidedLabel(size=11, tone="muted")
        heading_layout.addWidget(self._page_title)
        heading_layout.addWidget(self._page_subtitle)
        layout.addWidget(headings, 1)
        status_layout = QHBoxLayout()
        status_layout.setContentsMargins(0, 0, 0, 0)
        status_layout.setSpacing(6)
        self._status_dot = QFrame()
        self._status_dot.setFixedSize(6, 6)
        self._status_dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._status_busy = False
        self._status = label(size=11, tone="muted")
        self._status.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        status_layout.addWidget(self._status_dot)
        status_layout.addWidget(self._status)
        layout.addLayout(status_layout)
        return title

    def _build_welcome(self) -> _DesktopScroll:
        page = QWidget()
        page.setObjectName("desktopPage")
        layout = column(page, (22, 16, 22, 20))
        layout.addStretch(2)
        layout.addWidget(
            label(self.tr("How can I help?"), size=20, weight=500),
            0, Qt.AlignmentFlag.AlignHCenter,
        )
        layout.addSpacing(24)
        suggestions = QWidget()
        suggestions.setMaximumWidth(340)
        self._suggestions_box = suggestions
        suggestions.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        suggestions_layout = column(suggestions, (0, 0, 0, 0), 8)
        for action, glyph, text in (
            ("downloads", "folder", self.tr("Organize my Downloads")),
            ("screen", "monitor", self.tr("Help me with this screen")),
            ("document", "file", self.tr("Summarize a document")),
        ):
            button = action_button(text, "suggestion", 42)
            button.setAccessibleName(text)
            button.setText("")
            button_layout = row(button, (14, 0, 12, 0), 12)
            button_layout.addWidget(Glyph(glyph, 15))
            title = label(text, size=12, tone="sub")
            title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            button_layout.addWidget(title, 1)
            button_layout.addWidget(Glyph("arrow", 13, "faint"))
            button.clicked.connect(lambda _checked, action=action: self.suggestion_requested.emit(action))
            suggestions_layout.addWidget(button)
        self._add_centered(layout, suggestions)
        layout.addStretch(3)
        return _DesktopScroll(page)

    @staticmethod
    def _add_centered(layout, widget: QWidget) -> None:
        centered = QWidget()
        center_layout = row(centered, (0, 0, 0, 0))
        center_layout.addStretch()
        center_layout.addWidget(widget, 1)
        center_layout.addStretch()
        layout.addWidget(centered)

    def _build_timeline(self) -> _DesktopScroll:
        page = QWidget()
        page.setObjectName("desktopPage")
        layout = column(page, (20, 10, 20, 20))
        self._date = label(size=11, tone="faint")
        self._date.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._date)
        layout.addSpacing(14)
        timeline = QWidget()
        self._timeline_layout = column(timeline, (0, 0, 0, 0), 18)
        layout.addWidget(timeline)
        self._timeline_layout.addWidget(self._standalone_task)
        layout.addStretch(1)
        return _DesktopScroll(page)

    def _build_history(self) -> _DesktopScroll:
        page = QWidget()
        page.setObjectName("desktopPage")
        layout = column(page, (23, 10, 23, 26))
        back = IconButton(
            "back", self.tr("Back to conversation"), text=self.tr("Back to conversation"), glyph_size=15
        )
        back.setFixedHeight(29)
        back.clicked.connect(self.back_requested)
        layout.addWidget(back, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addSpacing(14)
        layout.addWidget(label(self.tr("Recent conversations"), size=11, tone="muted"))
        layout.addSpacing(10)
        list_widget = QWidget()
        self._history_layout = column(list_widget, (0, 0, 0, 0), 2)
        layout.addWidget(list_widget)
        layout.addStretch(1)
        return _DesktopScroll(page)

    def _build_footer(self) -> QWidget:
        footer = QWidget()
        footer.setObjectName("desktopFooter")
        footer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        footer.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        layout = column(footer, (16, 6, 16, 14), 0)
        self._composer = QFrame()
        self._composer.setObjectName("composer")
        composer_layout = column(self._composer, (13, 10, 10, 8), 4)
        attachments = QWidget()
        attachments.setObjectName("attachmentContents")
        attachments.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._attachments_layout = column(attachments, (0, 0, 0, 5), 5)
        self._attachment_area = QScrollArea()
        self._attachment_area.setAccessibleName(self.tr("Attached files"))
        self._attachment_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._attachment_area.setWidgetResizable(True)
        self._attachment_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._attachment_area.setWidget(attachments)
        viewport = self._attachment_area.viewport()
        viewport.setObjectName("attachmentViewport")
        viewport.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._attachment_area.hide()
        composer_layout.addWidget(self._attachment_area)

        self.input = DraftEdit()
        self.input.textChanged.connect(self._sync_send_button)
        self.input.submit_requested.connect(self._submit)
        self.input.focus_changed.connect(self._composer_focus_changed)
        composer_layout.addWidget(self.input)
        actions = QWidget()
        buttons = row(actions, (0, 0, 0, 0), 3)
        attach = IconButton("plus", self.tr("Attach a file"), glyph_size=15)
        attach.setFixedSize(28, 28)
        attach.clicked.connect(self.attachment_requested)
        buttons.addWidget(attach)
        self._screen_button = ScreenPillButton(
            self.tr("Screen context settings"), self.tr("Screen")
        )
        self._screen_button.setCheckable(True)
        self._screen_button.setFixedHeight(28)
        self._screen_button.clicked.connect(self._toggle_screen_popover)
        buttons.addWidget(self._screen_button)
        buttons.addStretch(1)
        self._microphone = IconButton(
            "mic", self.tr("Start voice input"), role="microphone", glyph_size=16,
            tone="sub", active_tone="panel",
        )
        self._microphone.setCheckable(True)
        self._microphone.setFixedSize(30, 30)
        self._microphone.clicked.connect(self.voice_requested)
        buttons.addWidget(self._microphone)
        buttons.addSpacing(4)
        self._send = IconButton(
            "up", self.tr("Send message"), role="sendButton", glyph_size=15,
            tone="panel", disabled_tone="faint",
        )
        self._send.setFixedSize(30, 30)
        self._send.clicked.connect(self._on_send_clicked)
        buttons.addWidget(self._send)
        composer_layout.addWidget(actions)
        layout.addWidget(self._composer)
        self._footer_status = ElidedLabel(size=10, tone="faint")
        self._footer_status.hide()
        return footer

    def _build_screen_popover(self) -> QFrame:
        popover = QFrame(self)
        popover.setObjectName("screenPopover")
        popover.setAccessibleName(self.tr("Screen context"))
        layout = column(popover, (15, 9, 12, 14), 6)
        heading = QWidget()
        heading_layout = row(heading, (0, 0, 0, 0), 0)
        heading_layout.addWidget(label(self.tr("Screen context"), size=12, weight=600))
        heading_layout.addStretch(1)
        self._close_screen = IconButton("x", self.tr("Close screen context"), glyph_size=15)
        self._close_screen.setFixedSize(28, 28)
        self._close_screen.clicked.connect(lambda: self._set_screen_popover(False, restore_focus=True))
        heading_layout.addWidget(self._close_screen)
        layout.addWidget(heading)
        self._screen_note = label(
            self.tr("Allow Friday to use the screen as context for your next request."),
            size=11, tone="muted", wrap=True,
        )
        layout.addWidget(self._screen_note)
        switch = QWidget()
        switch_layout = row(switch, (0, 4, 0, 0), 8)
        switch_layout.addWidget(label(self.tr("Use screen context"), size=12, wrap=True), 1)
        self._screen_control = Toggle(self.tr("Use screen context"))
        self._screen_control.clicked.connect(self._request_screen_change)
        switch_layout.addWidget(self._screen_control)
        layout.addWidget(switch)
        always_row = QWidget()
        always_layout = row(always_row, (0, 4, 0, 0), 8)
        always_layout.addWidget(label(self.tr("Keep enabled from startup"), size=11, tone="muted", wrap=True), 1)
        self._screen_always_control = Toggle(self.tr("Keep screen context enabled from startup"))
        self._screen_always_control.clicked.connect(
            lambda checked: self.setting_changed.emit("screen_context_always_on", checked)
        )
        always_layout.addWidget(self._screen_always_control)
        layout.addWidget(always_row)
        popover.hide()
        return popover

    def _build_settings(self, wave: AcousticWave) -> QWidget:
        overlay = _DismissLayer(self)
        overlay.setObjectName("settingsOverlay")
        overlay.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        overlay.clicked.connect(self.close_settings)
        overlay_layout = row(overlay, (0, 0, 0, 0))
        overlay_layout.addStretch(1)
        self._drawer = QFrame()
        self._drawer.setObjectName("settingsDrawer")
        self._drawer.setAccessibleName(self.tr("Settings"))
        drawer_layout = column(self._drawer, (0, 0, 0, 0))
        settings_page = QWidget()
        settings_page.setObjectName("desktopPage")
        settings_page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        settings_layout = column(settings_page, (19, 20, 19, 20))
        heading = QWidget()
        heading_layout = row(heading, (0, 0, 0, 0))
        heading_layout.addWidget(label(self.tr("Settings"), size=17, weight=600))
        heading_layout.addStretch(1)
        self._close_settings_button = IconButton("x", self.tr("Close settings"), role="headerButton")
        self._close_settings_button.setFixedSize(38, 38)
        self._close_settings_button.clicked.connect(self.close_settings)
        heading_layout.addWidget(self._close_settings_button)
        settings_layout.addWidget(heading)
        appearance = label(self.tr("APPEARANCE"), size=10, tone="muted", weight=600)
        settings_layout.addSpacing(27)
        settings_layout.addWidget(appearance)
        settings_layout.addSpacing(9)
        choices = QFrame()
        choices.setObjectName("themeSelect")
        choice_layout = row(choices, (4, 4, 4, 4), 3)
        self._theme_buttons = {}
        for key, text in (("dark", self.tr("Dark")), ("light", self.tr("Light"))):
            button = action_button(text, "themeChoice")
            button.setCheckable(True)
            button.clicked.connect(lambda _checked, key=key: self._request_theme_change(key))
            self._theme_buttons[key] = button
            choice_layout.addWidget(button, 1)
        settings_layout.addWidget(choices)
        settings_layout.addSpacing(16)
        settings_layout.addWidget(label(self.tr("Synth wave"), size=12, weight=500))
        settings_layout.addSpacing(6)
        self._wave_selector = WaveSelector(wave)
        self._wave_selector.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._wave_selector.changed.connect(lambda style: self.setting_changed.emit("wave_style", style))
        settings_layout.addWidget(self._wave_selector)
        settings_layout.addSpacing(23)
        settings_layout.addWidget(label(
            self.tr("INTERACTION"), size=10, tone="muted", weight=600
        ))
        settings_layout.addSpacing(8)
        self._highlights_control = Toggle(self.tr("On-screen visual cues"))
        self._highlights_control.setChecked(True)
        self._highlights_control.clicked.connect(
            lambda checked: self.setting_changed.emit("highlights", checked)
        )
        self._motion_control = Toggle(self.tr("Reduce motion"))
        self._motion_control.clicked.connect(
            lambda checked: self.setting_changed.emit("reduced_motion", checked)
        )
        settings_layout.addWidget(self._settings_card(
            self._setting_row(
                self.tr("On-screen visual cues"),
                self.tr("Show live cursor ring, click ripples, target boxes, and key presses while Friday works."),
                self._highlights_control,
                divider=False,
            ),
            self._setting_row(
                self.tr("Reduce motion"),
                self.tr("Disable nonessential interface animations."),
                self._motion_control,
                divider=True,
            ),
        ))
        settings_layout.addSpacing(23)
        settings_layout.addWidget(label(
            self.tr("FRIDAY MODE"), size=10, tone="muted", weight=600
        ))
        settings_layout.addSpacing(8)
        friday_output_choices = QFrame()
        friday_output_choices.setObjectName("themeSelect")
        friday_output_layout = row(friday_output_choices, (4, 4, 4, 4), 3)
        self._friday_output_buttons: dict[str, QPushButton] = {}
        for mode_key, mode_text in (
            ("voice", self.tr("Voice")),
            ("text", self.tr("Text Bubbles")),
        ):
            btn = action_button(mode_text, "themeChoice")
            btn.setObjectName(f"fridayOutputMode_{mode_key}")
            btn.setCheckable(True)
            btn.setChecked(mode_key == "voice")
            btn.clicked.connect(
                lambda _checked, mode_key=mode_key: self._on_friday_output_mode_clicked(mode_key)
            )
            self._friday_output_buttons[mode_key] = btn
            friday_output_layout.addWidget(btn, 1)
        settings_layout.addWidget(friday_output_choices)
        settings_layout.addSpacing(6)
        settings_layout.addWidget(label(
            self.tr("Choose whether Friday Mode replies aloud or displays floating OLED text bubbles."),
            size=11, tone="muted", wrap=True,
        ))
        settings_layout.addSpacing(23)
        settings_layout.addWidget(label(
            self.tr("PERMISSIONS"), size=10, tone="muted", weight=600
        ))
        settings_layout.addSpacing(8)
        self._settings_screen_always_control = Toggle(self.tr("Always allow screen context"))
        self._settings_screen_always_control.clicked.connect(
            lambda checked: self.setting_changed.emit("screen_context_always_on", checked)
        )
        self._verify_screen_button = action_button(self.tr("Verify"), "controlButton")
        self._verify_screen_button.setFixedHeight(30)
        self._verify_screen_button.clicked.connect(self.screen_permission_check_requested)
        settings_layout.addWidget(self._settings_card(
            self._setting_row(
                self.tr("Always allow screen context"),
                self.tr("Enable screen context automatically when Friday opens so visual tasks work without toggling per message."),
                self._settings_screen_always_control,
                divider=False,
            ),
            self._setting_row(
                self.tr("Screen capture access"),
                self.tr("Check or request desktop screen capture permission now."),
                self._verify_screen_button,
                divider=True,
            ),
        ))
        settings_layout.addSpacing(12)
        self._refresh_perms_button = action_button(self.tr("Re-check"), "controlButton")
        self._refresh_perms_button.setFixedHeight(28)
        self._refresh_perms_button.clicked.connect(self.permissions_refresh_requested)
        perms_header = QWidget()
        perms_header_layout = row(perms_header, (0, 0, 0, 0), 8)
        perms_header_layout.addWidget(label(
            self.tr("SYSTEM PERMISSIONS"), size=10, tone="muted", weight=600
        ), 1)
        perms_header_layout.addWidget(self._refresh_perms_button)
        settings_layout.addWidget(perms_header)
        settings_layout.addSpacing(6)
        self._system_perms_card = QFrame()
        self._system_perms_card.setObjectName("settingsCard")
        self._system_perms_layout = column(self._system_perms_card, (14, 12, 14, 12), 10)
        self._system_perms_layout.addWidget(label(
            self.tr("Checking OS permissions..."), size=11, tone="muted", wrap=True
        ))
        settings_layout.addWidget(self._system_perms_card)
        settings_layout.addSpacing(23)
        settings_layout.addWidget(label(
            self.tr("PRIVACY"), size=10, tone="muted", weight=600
        ))
        settings_layout.addSpacing(8)
        self._open_privacy_button = action_button(self.tr("Manage"), "controlButton")
        self._open_privacy_button.setFixedHeight(30)
        self._open_privacy_button.clicked.connect(self.open_privacy_settings)
        settings_layout.addWidget(self._settings_card(
            self._setting_row(
                self.tr("Improving Friday & Privacy"),
                self.tr("Manage optional sharing and saved diagnostic data."),
                self._open_privacy_button,
                divider=False,
            ),
        ))
        extra = QWidget()
        self._extra_settings = column(extra, (0, 0, 0, 0))
        settings_layout.addWidget(extra)
        settings_layout.addSpacing(24)
        settings_layout.addWidget(label(
            self.tr("About Friday"), size=11, tone="sub", weight=600, wrap=True,
        ))
        settings_layout.addSpacing(3)
        settings_layout.addWidget(label(
            self.tr("A desktop assistant for conversations and computer tasks."),
            size=11, tone="muted", wrap=True,
        ))
        settings_layout.addStretch(1)

        self._settings_main_page = _DesktopScroll(settings_page)
        self._privacy_settings_page = self._build_privacy_settings_page()
        self._settings_stack = QStackedWidget()
        self._settings_stack.addWidget(self._settings_main_page)
        self._settings_stack.addWidget(self._privacy_settings_page)
        drawer_layout.addWidget(self._settings_stack)
        overlay_layout.addWidget(self._drawer)
        overlay.hide()
        return overlay

    def _build_privacy_settings_page(self) -> _DesktopScroll:
        page = QWidget()
        page.setObjectName("desktopPage")
        page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        layout = column(page, (19, 20, 19, 20))

        heading = QWidget()
        heading_layout = row(heading, (0, 0, 0, 0), 8)
        self._privacy_back_button = IconButton("back", self.tr("Back to settings"), role="headerButton")
        self._privacy_back_button.setFixedSize(34, 34)
        self._privacy_back_button.clicked.connect(self.close_privacy_settings)
        heading_layout.addWidget(self._privacy_back_button)
        heading_layout.addWidget(label(self.tr("Improving Friday"), size=16, weight=600), 1)
        self._close_privacy_button = IconButton("x", self.tr("Close settings"), role="headerButton")
        self._close_privacy_button.setFixedSize(34, 34)
        self._close_privacy_button.clicked.connect(self.close_settings)
        heading_layout.addWidget(self._close_privacy_button)
        layout.addWidget(heading)

        layout.addSpacing(8)
        layout.addWidget(label(
            self.tr("Choose whether to share data to help improve Friday. Everything is off by default."),
            size=11, tone="muted", wrap=True,
        ))

        layout.addSpacing(20)
        layout.addWidget(label(self.tr("DATA & SHARING"), size=10, tone="muted", weight=600))
        layout.addSpacing(8)

        self._share_metrics_control = Toggle(self.tr("Share anonymous metrics & crashes"))
        self._share_metrics_control.clicked.connect(
            lambda checked: self.setting_changed.emit("share_metrics", checked)
        )
        self._share_logs_chats_control = Toggle(self.tr("Share redacted logs & chats"))
        self._share_logs_chats_control.clicked.connect(
            lambda checked: self.setting_changed.emit("share_logs_and_chats", checked)
        )
        self._open_logs_folder_button = action_button(self.tr("Open folder"), "controlButton")
        self._open_logs_folder_button.setFixedHeight(30)
        self._open_logs_folder_button.clicked.connect(self.open_logs_folder_requested)
        layout.addWidget(self._settings_card(
            self._setting_row(
                self.tr("Share anonymous metrics & crashes"),
                self.tr("Collect and send anonymous performance metrics and crash reports. Never includes chat text or files."),
                self._share_metrics_control,
                divider=False,
            ),
            self._setting_row(
                self.tr("Share redacted logs & chats"),
                self.tr("Collect and send redacted tool logs and conversations to help improve Friday's models."),
                self._share_logs_chats_control,
                divider=True,
            ),
            self._setting_row(
                self.tr("Saved data folder"),
                self.tr("Inspect or delete local diagnostic copies saved on your device anytime."),
                self._open_logs_folder_button,
                divider=True,
            ),
        ))

        layout.addSpacing(10)
        layout.addWidget(label(
            self.tr("Your chat history always stays on your device unless you opt in above."),
            size=10, tone="muted", wrap=True,
        ))

        layout.addSpacing(18)
        notice_card = QFrame()
        notice_card.setObjectName("settingsCard")
        notice_card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        notice_layout = column(notice_card, (14, 12, 14, 12), 5)
        notice_layout.addWidget(label(self.tr("Your privacy"), size=11, tone="sub", weight=600))
        for bullet in (
            self.tr("• Off by default. You can opt in or out anytime."),
            self.tr("• Enabling an option saves a local copy you can inspect in the folder above."),
            self.tr("• Detected secrets, passwords, and API keys are redacted before saving or sending."),
            self.tr("• Logs and chats may still contain personal details, so avoid sharing sensitive info."),
        ):
            notice_layout.addWidget(label(bullet, size=10, tone="muted", wrap=True))
        layout.addWidget(notice_card)
        layout.addStretch(1)
        return _DesktopScroll(page)

    @staticmethod
    def _settings_card(*rows: QWidget) -> QFrame:
        card = QFrame()
        card.setObjectName("settingsCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        card_layout = column(card, (14, 2, 14, 2), 0)
        for item in rows:
            card_layout.addWidget(item)
        return card

    @staticmethod
    def _setting_row(title: str, detail: str, control: QWidget, *, divider: bool = True) -> QWidget:
        widget = QWidget()
        if divider:
            widget.setObjectName("cardSection")
        widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        layout = row(widget, (0, 13, 0, 13), 12)
        description = QWidget()
        description_layout = column(description, (0, 0, 0, 0), 3)
        description_layout.addWidget(label(title, size=12, weight=500, wrap=True))
        description_layout.addWidget(label(detail, size=11, tone="muted", wrap=True))
        layout.addWidget(description, 1)
        layout.addWidget(control)
        return widget

    def add_setting_widget(self, widget: QWidget) -> None:
        """Place a controller-owned preference control inside the settings drawer."""
        self._extra_settings.addWidget(widget)
        self._sync_icons(widget)

    def set_header(self, title: str, subtitle: str, status: str, busy: bool = False) -> None:
        self._page_title.set_full_text(title)
        self._page_subtitle.set_full_text(subtitle)
        self._page_subtitle.setVisible(bool(subtitle.strip()))
        clean_status = status.strip()
        show_status = bool(clean_status) and clean_status.lower() != "idle"
        self._status.setText(clean_status if show_status else "")
        self._status.setVisible(show_status)
        self._status_dot.setVisible(show_status)
        self._status_busy = busy
        self._sync_status_dot()

    def set_footer_status(self, text: str) -> None:
        self._footer_status.set_full_text(text)

    def set_theme(self, theme: str) -> None:
        if theme not in PALETTES:
            raise ValueError(f"Unsupported desktop theme: {theme}")
        self._theme = theme
        self.setStyleSheet(stylesheet(theme))
        self._wave_selector.set_theme(theme)
        palette = self.input.palette()
        palette.setColor(QPalette.ColorRole.PlaceholderText, color(theme, "muted"))
        self.input.setPalette(palette)
        self._sync_status_dot()
        for choice, button in self._theme_buttons.items():
            button.setChecked(choice == theme)
        self._sync_icons(self)
        for _, turn in self._turns:
            if isinstance(turn, AssistantTurn):
                turn.set_theme(theme)
        for history_row in self._history_page.findChildren(HistoryRow):
            history_row.set_theme(theme)
        for card in self._task_cards.values():
            card.set_theme(theme)

    def _on_friday_output_mode_clicked(self, mode: str) -> None:
        norm = "text" if str(mode).strip().lower() == "text" else "voice"
        for key, btn in self._friday_output_buttons.items():
            btn.setChecked(key == norm)
        self.setting_changed.emit("friday_output_mode", norm)

    def set_preferences(
        self,
        *,
        wave_style: int | None = None,
        highlights: bool | None = None,
        reduced_motion: bool | None = None,
        friday_output_mode: str | None = None,
        screen_enabled: bool | None = None,
        screen_always_on: bool | None = None,
        share_metrics: bool | None = None,
        share_logs_and_chats: bool | None = None,
    ) -> None:
        if wave_style is not None:
            self._wave_selector.set_style(wave_style)
        if highlights is not None:
            self._highlights_control.setChecked(highlights)
        if reduced_motion is not None:
            self._reduced_motion = reduced_motion
            self._motion_control.setChecked(reduced_motion)
            self._wave_selector.set_reduced_motion(reduced_motion)
            for _, turn in self._turns:
                if isinstance(turn, AssistantTurn):
                    turn.set_reduced_motion(reduced_motion)
        if friday_output_mode is not None:
            norm = "text" if str(friday_output_mode).strip().lower() == "text" else "voice"
            for key, btn in self._friday_output_buttons.items():
                btn.setChecked(key == norm)
        if screen_enabled is not None:
            self._screen_control.setChecked(screen_enabled)
            self._sync_screen_button()
        if screen_always_on is not None:
            self._screen_always_control.setChecked(screen_always_on)
            self._settings_screen_always_control.setChecked(screen_always_on)
        if share_metrics is not None:
            self._share_metrics_control.setChecked(share_metrics)
        if share_logs_and_chats is not None:
            self._share_logs_chats_control.setChecked(share_logs_and_chats)

    def set_screen_available(self, available: bool, detail: str | None = None) -> None:
        """Explain screen context availability for the current desktop backend."""
        self._screen_control.setEnabled(available)
        self._screen_always_control.setEnabled(available)
        self._settings_screen_always_control.setEnabled(available)
        self._verify_screen_button.setEnabled(available)
        if detail is not None:
            self._screen_note.setText(detail)
        elif available:
            self._screen_note.setText(
                self.tr("Allow Friday to use the screen as context for your next request.")
            )
        self._position_popovers()

    def set_listening(self, listening: bool) -> None:
        self._microphone.setChecked(listening)
        name = self.tr("Stop voice input") if listening else self.tr("Start voice input")
        self._microphone.setAccessibleName(name)
        self._microphone.setToolTip(name)

    def set_submission_available(self, available: bool) -> None:
        """Temporarily gate new submissions while the controller owns a running task."""
        self._submission_available = available
        self._microphone.setEnabled(available)
        self._sync_send_button()

    def set_attachments(self, paths: Sequence[str]) -> None:
        """Show controller-approved file paths without opening or reading them."""
        paths = tuple(paths)
        if paths == self._attachments:
            return
        focused = QApplication.focusWidget()
        focused_chip = focused.parentWidget() if focused is not None else None
        focused_index = self._attachments_layout.indexOf(focused_chip) if focused_chip is not None else -1
        self._attachments = paths
        clear_layout(self._attachments_layout)
        removers = []
        for path in paths:
            name = Path(path).name or path
            chip = QWidget()
            chip.setObjectName("attachmentChip")
            chip.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
            layout = row(chip, (8, 2, 3, 2), 5)
            layout.addWidget(Glyph("file", 13))
            file_name = ElidedLabel(size=11, tone="sub")
            file_name.set_full_text(name)
            layout.addWidget(file_name, 1)
            remove = IconButton("x", self.tr("Remove attached file"), glyph_size=13)
            remove.setFixedSize(22, 22)
            remove.setAccessibleDescription(name)
            remove.clicked.connect(lambda _checked, path=path: self.attachment_removed.emit(path))
            layout.addWidget(remove)
            self._attachments_layout.addWidget(chip)
            self._sync_icons(chip)
            removers.append(remove)
        self._update_composer_limits()
        self._attachment_area.setVisible(bool(paths))
        if focused_index >= 0:
            if removers:
                remove = removers[min(focused_index, len(removers) - 1)]
                remove.setFocus(Qt.FocusReason.OtherFocusReason)
                self._attachment_area.ensureWidgetVisible(remove, 0, 2)
            else:
                self.input.setFocus(Qt.FocusReason.OtherFocusReason)
        self._sync_send_button()

    def draft(self) -> str:
        return self.input.toPlainText()

    def set_draft(self, text: str, placeholder: str | None = None) -> None:
        if placeholder is not None:
            self.input.setPlaceholderText(placeholder)
        if text != self.draft():
            self.input.setPlainText(text)

    def clear_draft(self) -> None:
        self.input.clear()

    def focus_input(self) -> None:
        if not self._settings_layer.isVisible():
            if self._pages.currentWidget() is self._history_page:
                self.back_requested.emit()
            self.input.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def show_welcome(self) -> None:
        self._show_page(self._welcome)
        self._titlebar.hide()
        self.set_header("", "", "")

    def show_conversation(
        self,
        messages: Sequence[MessageView],
        task: TaskView | None = None,
        date_label: str = "Today",
        *,
        tasks: Mapping[int, TaskView] | None = None,
    ) -> None:
        """Render a transcript with task cards keyed by their message indices."""
        scrollbar = self._timeline.verticalScrollBar()
        stick_to_bottom = scrollbar.maximum() - scrollbar.value() <= 32
        switched = self._pages.currentWidget() is not self._timeline
        self._date.setText(date_label)
        self._date.setVisible(bool(date_label))
        self._sync_turns(messages)
        if tasks is None:
            tasks = {len(messages) - 1: task} if task is not None else {}
        self._sync_tasks(tasks)
        self._show_page(self._timeline)
        self._titlebar.show()
        if switched:
            self.set_header(self.tr("Conversation"), "", "")
        if switched or stick_to_bottom:
            self._timeline.scroll_to_bottom()

    @property
    def _task(self) -> TaskCard | None:
        """The most recent card, retained for existing single-task consumers."""
        return next(reversed(self._task_cards.values()), None)

    def show_history(self, entries: Sequence[HistoryEntry]) -> None:
        """Render an MRU list from the controller and emit the selected stable ID."""
        entries = tuple(entries)
        if entries != self._history:
            self._history = entries
            clear_layout(self._history_layout)
            for entry in entries:
                self._add_history_row(entry)
            if not entries:
                empty = label(
                    self.tr("No conversations yet.\nStart a conversation and it will appear here."),
                    size=12, tone="muted", wrap=True,
                )
                empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
                empty.setMinimumHeight(101)
                self._history_layout.addWidget(empty)
            self._sync_icons(self._history_page)
            if abs(self._zoom_factor - 1.0) >= 0.005:
                self._apply_zoom_to(self._history_page)
        self._show_page(self._history_page)
        self._titlebar.show()
        self.set_header(self.tr("History"), "", self._status.text(), self._status_busy)

    def open_settings(self) -> None:
        self._settings_stack.setCurrentWidget(self._settings_main_page)
        if self._settings_layer.isVisible():
            return
        focused = QApplication.focusWidget()
        self._settings_focus = focused if focused is not None and self.isAncestorOf(focused) else None
        self._set_screen_popover(False)
        self._settings_layer.setGeometry(self.rect())
        self._settings_layer.show()
        self._settings_layer.raise_()
        self._content.setDisabled(True)
        self._close_settings_button.setFocus(Qt.FocusReason.PopupFocusReason)
        self._sync_escape_shortcut()
        self.permissions_refresh_requested.emit()

    def open_privacy_settings(self) -> None:
        if not self._settings_layer.isVisible():
            self.open_settings()
        self._settings_stack.setCurrentWidget(self._privacy_settings_page)
        self._privacy_settings_page.verticalScrollBar().setValue(0)
        self._privacy_back_button.setFocus(Qt.FocusReason.PopupFocusReason)

    def close_privacy_settings(self) -> None:
        self._settings_stack.setCurrentWidget(self._settings_main_page)
        self._open_privacy_button.setFocus(Qt.FocusReason.PopupFocusReason)

    def close_settings(self) -> None:
        if not self._settings_layer.isVisible():
            return
        self._settings_stack.setCurrentWidget(self._settings_main_page)
        self._settings_layer.hide()
        self._content.setEnabled(True)
        focus = self._settings_focus or self._settings_button
        self._settings_focus = None
        focus.setFocus(Qt.FocusReason.PopupFocusReason)
        self._sync_escape_shortcut()

    def dismiss_overlay(self) -> bool:
        """Handle Escape for settings or the screen popover before a host hides the window."""
        if self._settings_layer.isVisible():
            self.close_settings()
            return True
        if self._screen_popover.isVisible():
            self._set_screen_popover(False, restore_focus=True)
            return True
        return False

    def _build_permissions_banner(self) -> QFrame:
        banner = QFrame()
        banner.setObjectName("settingsCard")
        banner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        layout = row(banner, (12, 8, 12, 8), 8)
        self._permissions_banner_label = label(
            self.tr("Some OS permissions need setup."),
            size=11,
            tone="sub",
            wrap=True,
        )
        layout.addWidget(self._permissions_banner_label, 1)
        review_btn = action_button(self.tr("Review"), "controlButton")
        review_btn.setFixedHeight(26)
        review_btn.clicked.connect(self.open_settings)
        layout.addWidget(review_btn)
        dismiss_btn = action_button(self.tr("Dismiss"), "controlButton")
        dismiss_btn.setFixedHeight(26)
        dismiss_btn.clicked.connect(self._on_dismiss_permissions_banner)
        layout.addWidget(dismiss_btn)
        banner.hide()
        return banner

    def _on_dismiss_permissions_banner(self) -> None:
        self._permissions_banner.hide()
        self.permissions_banner_dismissed.emit()

    def set_permission_checks(self, checks: list[object], *, banner_dismissed: bool = False) -> None:
        """Render OS permission doctor rows inside Settings -> Permissions and update banner."""
        while self._system_perms_layout.count():
            item = self._system_perms_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        actionable = [
            c for c in checks
            if getattr(c, "status", "info") in ("warn", "missing")
        ]
        if actionable and not banner_dismissed:
            count = len(actionable)
            self._permissions_banner_label.setText(
                self.tr("{0} OS permission(s) need attention for full automation & voice.").format(count)
            )
            self._permissions_banner.show()
        else:
            self._permissions_banner.hide()

        status_labels = {
            "ok": self.tr("OK"),
            "warn": self.tr("Setup"),
            "missing": self.tr("Blocked"),
            "info": self.tr("Info"),
        }
        if not checks:
            self._system_perms_layout.addWidget(label(
                self.tr("No permission checks available for this platform."),
                size=11, tone="muted", wrap=True,
            ))
            return

        for idx, chk in enumerate(checks):
            name = str(getattr(chk, "name", "") or "").replace("_", " ").title()
            status = str(getattr(chk, "status", "info") or "info")
            detail = str(getattr(chk, "detail", "") or "")
            remediation = str(getattr(chk, "remediation", "") or "")
            settings_uri = str(getattr(chk, "settings_uri", "") or "")
            auto_fixable = bool(getattr(chk, "auto_fixable", False))
            tag = status_labels.get(status, "Info")

            row_widget = QWidget()
            row_layout = row(row_widget, (0, 0, 0, 0), 8)
            text_col = QWidget()
            text_layout = column(text_col, (0, 0, 0, 0), 2)
            text_layout.addWidget(label(f"[{tag}] {name}", size=11, tone="text" if status == "ok" else "sub", weight=600, wrap=True))
            desc = detail if status == "ok" or not remediation else f"{detail} {remediation}"
            text_layout.addWidget(label(desc, size=10, tone="muted", wrap=True))
            row_layout.addWidget(text_col, 1)

            if status in ("warn", "missing") and settings_uri:
                btn = action_button(self.tr("Open"), "controlButton")
                btn.setFixedHeight(26)
                btn.clicked.connect(
                    lambda _c=False, uri=settings_uri: self.permission_action_requested.emit("open_uri", uri)
                )
                row_layout.addWidget(btn)
            elif status in ("warn", "missing") and auto_fixable:
                btn = action_button(self.tr("Setup"), "controlButton")
                btn.setFixedHeight(26)
                btn.clicked.connect(
                    lambda _c=False, chk_name=str(getattr(chk, "name", "")): self.permission_action_requested.emit("fix", chk_name)
                )
                row_layout.addWidget(btn)

            if idx > 0:
                div = QFrame()
                div.setObjectName("settingsDivider")
                div.setFixedHeight(1)
                self._system_perms_layout.addWidget(div)
            self._system_perms_layout.addWidget(row_widget)

    def show_notice(self, text: str) -> None:
        """Display a brief in-app status message from the controller."""
        self._toast.setText(text)
        self._toast.show()
        self._toast.raise_()
        self._position_popovers()
        self._toast_timer.start(2800)

    def hideEvent(self, event) -> None:
        self._toast_timer.stop()
        self._toast.hide()
        super().hideEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_composer_limits()
        self._settings_layer.setGeometry(self.rect())
        self._drawer.setFixedWidth(min(360, self.width()))
        self._position_popovers()

    def _update_composer_limits(self) -> None:
        available_height = self.height() - self._base_height
        # Keep growing drafts and file chips from taking the entire timeline.
        timeline_headroom = max(self.TIMELINE_HEADROOM, available_height // 3)
        extra_height = max(0, available_height - timeline_headroom)
        attachment_height = 0
        if self._attachments:
            attachment_height = min(
                self._attachments_layout.sizeHint().height(),
                max(self.MIN_ATTACHMENT_HEIGHT, extra_height // 2),
            )
            self._attachment_area.setFixedHeight(attachment_height)
        self.input.set_height_limit(DraftEdit.MIN_HEIGHT + extra_height - attachment_height)

    @property
    def zoom_factor(self) -> float:
        return self._zoom_factor

    def set_zoom(self, factor: float, *, notify: bool = True) -> None:
        clamped = round(max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(factor))), 2)
        if abs(clamped - self._zoom_factor) < 0.005:
            if notify:
                self.show_notice(self.tr("Zoom {0}%").format(int(round(self._zoom_factor * 100))))
            return
        self._zoom_factor = clamped
        self._apply_zoom_to(self)
        self._update_composer_limits()
        self._position_popovers()
        if notify:
            self.show_notice(self.tr("Zoom {0}%").format(int(round(self._zoom_factor * 100))))
            self.setting_changed.emit("ui_zoom", self._zoom_factor)

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom_factor + self.ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom_factor - self.ZOOM_STEP)

    def reset_zoom(self) -> None:
        self.set_zoom(1.0)

    def _apply_zoom_to(self, root: QWidget) -> None:
        factor = self._zoom_factor
        targets = [root] if isinstance(root, (QLabel, QTextEdit, QPushButton)) else []
        targets.extend(root.findChildren((QLabel, QTextEdit, QPushButton)))
        for widget in targets:
            if isinstance(widget, Glyph):
                widget.set_scale(factor)
                continue
            if isinstance(widget, IconButton):
                widget.set_scale(factor)
            base = widget.property("_base_font_pt")
            if base is None:
                px = widget.font().pixelSize()
                if px > 0:
                    base = float(px)
                    widget.setProperty("_base_font_pt", base)
                else:
                    pt = widget.font().pointSizeF()
                    if pt > 0:
                        base = float(pt)
                        widget.setProperty("_base_font_pt", base)
            if base is not None:
                font = widget.font()
                scaled_px = max(8, int(round(float(base) * factor)))
                if font.pixelSize() != scaled_px:
                    font.setPixelSize(scaled_px)
                    widget.setFont(font)
                if isinstance(widget, QTextEdit):
                    widget.document().setDefaultFont(widget.font())
            base_min_h = widget.property("_base_min_h")
            if base_min_h is not None:
                widget.setMinimumHeight(max(24, int(round(int(base_min_h) * factor))))
            if isinstance(widget, ElidedLabel):
                widget.refit_text()
            elif isinstance(widget, SelectableText):
                widget.refit_height()
        for turn in root.findChildren(UserTurn):
            turn.refit_geometry()
        if root is self:
            self.input.set_scale(factor)
            self._header_bar.setFixedHeight(max(42, int(round(52 * factor))))
            dot = max(5, int(round(6 * factor)))
            self._status_dot.setFixedSize(dot, dot)
            self._sync_status_dot()
            self._suggestions_box.setMaximumWidth(int(round(340 * factor)))
        elif root.isAncestorOf(self.input):
            self.input.set_scale(factor)

    def eventFilter(self, obj, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.Type.Wheel and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_in()
                return True
            if delta < 0:
                self.zoom_out()
                return True
        if etype == QEvent.Type.KeyPress and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            focused = QApplication.focusWidget()
            in_composer = focused is self.input
            if not in_composer and self._pages.currentWidget() is self._timeline:
                if event.key() == Qt.Key.Key_C and self._selection_manager.has_selection():
                    if self._selection_manager.copy_selection():
                        self.show_notice(self.tr("Copied selection"))
                        return True
                if event.key() == Qt.Key.Key_A:
                    if self._selection_manager.select_all():
                        return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and self._pages.currentWidget() is self._timeline:
            focused = QApplication.focusWidget()
            if focused is not self.input:
                if event.key() == Qt.Key.Key_C and self._selection_manager.copy_selection():
                    self.show_notice(self.tr("Copied selection"))
                    event.accept()
                    return
                if event.key() == Qt.Key.Key_A and self._selection_manager.select_all():
                    event.accept()
                    return
        super().keyPressEvent(event)

    def event(self, event: QEvent) -> bool:
        result = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest and hasattr(self, "_screen_popover"):
            self._position_popovers()
        return result

    def _show_page(self, page: _DesktopScroll) -> None:
        if self._pages.currentWidget() is not page:
            self._pages.setCurrentWidget(page)
        self._history_button.setChecked(page is self._history_page)
        self._new_button.setVisible(page is self._timeline)

    def _sync_turns(self, messages: Sequence[MessageView]) -> None:
        for index, (role, widget) in enumerate(self._turns):
            if index == len(messages) or messages[index].role != role:
                for _, obsolete in self._turns[index:]:
                    self._timeline_layout.removeWidget(obsolete)
                    obsolete.hide()
                    obsolete.deleteLater()
                del self._turns[index:]
                break
            widget.set_message(messages[index])
        for message in messages[len(self._turns):]:
            turn = (
                UserTurn(message)
                if message.role == "user"
                else AssistantTurn(message, theme=self._theme, reduced_motion=self._reduced_motion)
            )
            self._timeline_layout.insertWidget(len(self._turns), turn)
            turn.show()
            self._turns.append((message.role, turn))
            self._sync_icons(turn)
            self._selection_manager.watch_subtree(turn)
            turn.message.installEventFilter(self)
            turn.message.viewport().installEventFilter(self)
            if abs(self._zoom_factor - 1.0) >= 0.005:
                self._apply_zoom_to(turn)

    def _sync_tasks(self, tasks: Mapping[int, TaskView]) -> None:
        previous = self._task_cards
        cards = {}
        changed_hosts = {self._standalone_task}
        for index, model in sorted(tasks.items()):
            turn = self._turns[index][1] if 0 <= index < len(self._turns) else None
            host = turn.task_slot if isinstance(turn, AssistantTurn) else self._standalone_task
            card = cards.get(model.id) or previous.pop(model.id, None)
            if card is None:
                card = TaskCard(model)
                card.action_requested.connect(self.task_action)
                card.approval_decided.connect(self.approval_decided)
                card.set_theme(self._theme)
            else:
                card.update_model(model)
            self._selection_manager.watch_subtree(card)
            if abs(self._zoom_factor - 1.0) >= 0.005:
                self._apply_zoom_to(card)
            old_host = card.parentWidget()
            if old_host is not host:
                if old_host is not None:
                    changed_hosts.add(old_host)
                host.layout().addWidget(card)
                card.show()
                changed_hosts.add(host)
            cards[model.id] = card
        for obsolete in previous.values():
            host = obsolete.parentWidget()
            host.layout().removeWidget(obsolete)
            changed_hosts.add(host)
            obsolete.hide()
            obsolete.deleteLater()
        for host in changed_hosts:
            has_card = host.layout().count() > 0
            if host.isHidden() == has_card:
                host.setVisible(has_card)
        self._task_cards = cards

    def _add_history_row(self, entry: HistoryEntry) -> None:
        item = HistoryRow(entry, theme=self._theme)
        item.opened.connect(self.conversation_requested)
        item.delete_requested.connect(self.conversation_delete_requested)
        self._history_layout.addWidget(item)

    def _sync_icons(self, widget: QWidget) -> None:
        for glyph in widget.findChildren(Glyph):
            glyph.set_theme(self._theme)
        for button in widget.findChildren(IconButton):
            button.set_theme(self._theme)

    def _request_theme_change(self, theme: str) -> None:
        changed = theme != self._theme
        self.set_theme(theme)
        if changed:
            self.setting_changed.emit("theme", theme)

    def _request_screen_change(self, enabled: bool) -> None:
        self._sync_screen_button()
        self.screen_changed.emit(enabled)

    def _sync_screen_button(self) -> None:
        active = self._screen_control.isChecked()
        self._screen_button.setChecked(active or self._screen_popover.isVisible())
        self._screen_button.set_screen_active(active)
        tip = self.tr("Screen context is on") if active else self.tr("Screen context settings")
        self._screen_button.setToolTip(tip)

    def _toggle_screen_popover(self) -> None:
        self._set_screen_popover(not self._screen_popover.isVisible())

    def _set_screen_popover(self, opened: bool, *, restore_focus: bool = False) -> None:
        self._screen_popover.setVisible(opened)
        if opened:
            self._position_popovers()
            self._screen_popover.raise_()
            self._screen_control.setFocus(Qt.FocusReason.PopupFocusReason)
        elif restore_focus:
            self._screen_button.setFocus(Qt.FocusReason.PopupFocusReason)
        self._sync_screen_button()
        self._sync_escape_shortcut()

    def _sync_escape_shortcut(self) -> None:
        self._dismiss_shortcut.setEnabled(
            self._settings_layer.isVisible() or self._screen_popover.isVisible()
        )

    def _position_popovers(self) -> None:
        footer_top = self._footer.mapTo(self, QPoint(0, 0)).y()
        if self._screen_popover.isVisible():
            width = max(1, self.width() - 32)
            height = self._screen_popover.heightForWidth(width)
            if height < 0:
                height = self._screen_popover.sizeHint().height()
            self._screen_popover.setGeometry(16, max(0, footer_top - height - 7), width, height)
        if self._toast.isVisible():
            width = min(self.width() - 32, self._toast.fontMetrics().horizontalAdvance(self._toast.text()) + 40)
            height = self._toast.heightForWidth(width)
            if height < 0:
                height = self._toast.sizeHint().height()
            self._toast.setGeometry((self.width() - width) // 2, max(0, footer_top - height - 12), width, height)

    def _sync_status_dot(self) -> None:
        shade = PALETTES[self._theme]["accent" if self._status_busy else "muted"]
        radius = max(2, self._status_dot.width() // 2)
        self._status_dot.setStyleSheet(f"background: {shade}; border-radius: {radius}px;")

    def _composer_focus_changed(self, focused: bool) -> None:
        self._composer.setProperty("focused", focused)
        refresh_style(self._composer)

    def _sync_send_button(self) -> None:
        stopping = not self._submission_available
        if self._send.property("stopping") != stopping:
            self._send.setProperty("stopping", stopping)
            refresh_style(self._send)
        if stopping:
            self._send.set_glyph("stop_solid")
            name = self.tr("Stop response")
            self._send.setToolTip(name)
            self._send.setAccessibleName(name)
            self._send.setEnabled(True)
        else:
            self._send.set_glyph("up")
            name = self.tr("Send message")
            self._send.setToolTip(name)
            self._send.setAccessibleName(name)
            self._send.setEnabled(bool(self.draft().strip() or self._attachments))

    def _on_send_clicked(self) -> None:
        if not self._submission_available:
            self.stop_requested.emit()
            return
        self._submit()

    def _submit(self) -> None:
        if self._submission_available and bool(self.draft().strip() or self._attachments):
            self.submitted.emit(self.draft().strip())

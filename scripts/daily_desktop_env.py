#!/usr/bin/env python3
"""
Hardened Stateful 1024x576 Desktop Environment & Anti-Cheat Deterministic Verifier.

Provides an interactive, visually rendered desktop (Spotify, Browser/YouTube,
Presentation, Calendar, Text Editor, Mail, File Manager, Clock/Timer, Spreadsheet, Game)
backed by real filesystem artifacts without any cheats, auto-padding, or silent fallbacks.
"""

from __future__ import annotations

import ast
import base64
import csv
import io
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def _slugify(text: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return slug or fallback


@dataclass
class DesktopState:
    root_dir: Path
    width: int = 1024
    height: int = 576
    open_windows: list[str] = field(default_factory=list)
    active_app: str = ""
    focused_field: str = ""
    last_action_log: str = "Desktop ready."

    # Spotify
    spotify_query: str = ""
    spotify_results: list[str] = field(default_factory=list)
    spotify_playing: bool = False
    spotify_track: str = ""

    # Browser / YouTube / Web Docs & Articles
    browser_url: str = "https://www.google.com"
    browser_search_query: str = ""
    browser_page: str = "home"  # home | search_results | article_view | youtube_home | youtube_results | youtube_playing | weather_results
    browser_article_title: str = ""
    youtube_query: str = ""
    youtube_playing: bool = False

    # Presentation (zero auto-padding)
    pres_title: str = ""
    pres_slides: list[str] = field(default_factory=list)
    pres_saved_path: str = ""

    # Calendar (zero hardcoded defaults)
    cal_title: str = ""
    cal_date: str = ""
    cal_time: str = ""
    cal_duration_min: int = 0
    cal_saved_path: str = ""

    # Text Editor (zero hardcoded filename fallback)
    editor_filename: str = ""
    editor_content: str = ""
    editor_saved_path: str = ""

    # Mail (zero hardcoded subject/body/recipient defaults)
    mail_to: str = ""
    mail_subject: str = ""
    mail_body: str = ""
    mail_draft_path: str = ""
    mail_sent: bool = False

    # Files (strict cwd; never teleports to Downloads)
    files_cwd: str = "Home"
    files_selected_item: str = ""
    files_rename_target: str = ""
    files_move_dest: str = ""
    files_folders: list[str] = field(default_factory=lambda: ["Documents", "Downloads", "Desktop"])

    # Clock (zero hardcoded 25-min auto-fill)
    timer_minutes: int = 0
    timer_running: bool = False

    # Spreadsheet
    sheet_path: str = ""
    sheet_headers: list[str] = field(default_factory=lambda: ["Item", "Category", "Amount"])
    sheet_rows: list[list[str]] = field(default_factory=list)
    sheet_total: float | None = None

    # Game
    game_name: str = ""
    game_round_active: bool = False
    game_moves: int = 0
    game_score: int = 0

    def reset_fs(self) -> None:
        if self.root_dir.exists():
            shutil.rmtree(self.root_dir)
        for sub in ("Desktop", "Downloads", "Documents", "Calendar", "Mail/drafts"):
            (self.root_dir / sub).mkdir(parents=True, exist_ok=True)


class StatefulDesktopEnv:
    """Hardened interactive desktop environment without cheats, auto-padding, or silent defaults."""

    APP_ALIASES = {
        "spotify": "Spotify",
        "browser": "Browser",
        "firefox": "Browser",
        "chrome": "Browser",
        "chromium": "Browser",
        "youtube": "Browser",
        "presentation": "Presentation",
        "impress": "Presentation",
        "libreoffice impress": "Presentation",
        "powerpoint": "Presentation",
        "slides": "Presentation",
        "calendar": "Calendar",
        "korganizer": "Calendar",
        "text editor": "Editor",
        "editor": "Editor",
        "kate": "Editor",
        "kwrite": "Editor",
        "notepad": "Editor",
        "notes": "Editor",
        "mail": "Mail",
        "email": "Mail",
        "thunderbird": "Mail",
        "kmail": "Mail",
        "file manager": "Files",
        "files": "Files",
        "dolphin": "Files",
        "clock": "Clock",
        "timer": "Clock",
        "pomodoro": "Clock",
        "kclock": "Clock",
        "spreadsheet": "Spreadsheet",
        "calc": "Spreadsheet",
        "excel": "Spreadsheet",
        "game": "Game",
        "chess": "Game",
        "puzzle": "Game",
        "quick puzzle": "Game",
        "quick puzzle game": "Game",
    }

    def __init__(self, sandbox_root: Path) -> None:
        self.state = DesktopState(root_dir=sandbox_root)
        self.state.reset_fs()

    def _canonical_app(self, name: str) -> str:
        low = name.strip().lower()
        for k, v in self.APP_ALIASES.items():
            if k in low:
                return v
        return name.strip().title()

    def open_app(self, app_name: str) -> str:
        app = self._canonical_app(app_name)
        if app == "Desktop":
            self.state.active_app = ""
            self.state.focused_field = ""
            self.state.last_action_log = "Desktop ready."
            return self.state.last_action_log
        if app not in self.state.open_windows:
            self.state.open_windows.append(app)
        self.state.active_app = app
        self.state.focused_field = ""
        if "youtube" in app_name.lower() and app == "Browser":
            self.state.browser_url = "https://www.youtube.com"
            self.state.browser_page = "youtube_home"
        self.state.last_action_log = f"Opened {app}"
        return self.state.last_action_log

    def _click_target(self, target: str) -> str:
        t = target.lower().strip()
        app = self.state.active_app

        # Taskbar / desktop icon clicks
        for alias, canon in self.APP_ALIASES.items():
            if alias in t and ("icon" in t or "taskbar" in t or app in ("", "Desktop")):
                return self.open_app(canon)

        if app == "Spotify":
            if "search" in t:
                self.state.focused_field = "spotify_search"
                return "Focused Spotify search bar"
            if "play" in t:
                if self.state.spotify_query and self.state.spotify_results:
                    self.state.spotify_playing = True
                    self.state.spotify_track = self.state.spotify_results[0]
                    return f"Playing Spotify: {self.state.spotify_track}"
                return "Error: Search for a track or playlist before clicking Play Button"

        if app == "Browser":
            if "youtube" in t and ("tab" in t or "url" in t or "address" in t or "link" in t or "button" in t):
                if self.state.browser_page in ("youtube_home", "youtube_results", "youtube_playing"):
                    return f"Already on YouTube ({self.state.browser_page})"
                self.state.browser_url = "https://www.youtube.com"
                self.state.browser_page = "youtube_home"
                return "Navigated to YouTube"
            if "search" in t or "address" in t or "url" in t or "input" in t:
                self.state.focused_field = "Search Bar"
                return "Focused Browser search/address bar"
            if "article" in t or "doc" in t or "open result" in t or "first result" in t:
                if self.state.browser_page == "search_results" and self.state.browser_search_query:
                    self.state.browser_page = "article_view"
                    self.state.browser_article_title = f"Article: {self.state.browser_search_query}"
                    return f"Opened article: {self.state.browser_article_title}"
                return "Error: Search first before opening an article"
            if "play" in t or "first video" in t or "video" in t or "thumbnail" in t:
                if self.state.browser_page == "youtube_results" and self.state.youtube_query:
                    self.state.youtube_playing = True
                    self.state.browser_page = "youtube_playing"
                    return f"Playing YouTube video: {self.state.youtube_query}"
                return "Error: Search on YouTube first before clicking Play"

        if app == "Presentation":
            if "add slide" in t or "new slide" in t:
                self.state.focused_field = "pres_slide"
                return "Focused new slide content input (type slide content next)"
            if "save" in t or "desktop" in t:
                return self._save_presentation()
            if "title" in t:
                self.state.focused_field = "pres_title"
                return "Focused presentation title"
            if "slide" in t or "content" in t or "text" in t:
                self.state.focused_field = "pres_slide"
                return "Focused slide content input"

        if app == "Calendar":
            if "save" in t:
                return self._save_calendar_event()
            if "title" in t or "event" in t or "name" in t:
                self.state.focused_field = "cal_title"
                return "Focused calendar event title"
            if "date" in t:
                self.state.focused_field = "cal_date"
                return "Focused calendar date"
            if "time" in t:
                self.state.focused_field = "cal_time"
                return "Focused calendar time"
            if "duration" in t or "min" in t:
                self.state.focused_field = "cal_duration"
                return "Focused calendar duration"

        if app == "Editor":
            if "save" in t:
                return self._save_editor_file()
            if "file" in t or "name" in t:
                self.state.focused_field = "editor_filename"
                return "Focused editor filename"
            if "text" in t or "area" in t or "body" in t or "content" in t:
                self.state.focused_field = "editor_content"
                return "Focused editor text area"

        if app == "Mail":
            if "save" in t or "draft" in t:
                return self._save_mail_draft()
            if "send" in t:
                return "Error: Direct Send requires human confirmation; save draft instead"
            if "to" in t or "recipient" in t:
                self.state.focused_field = "mail_to"
                return "Focused email recipient"
            if "subject" in t:
                self.state.focused_field = "mail_subject"
                return "Focused email subject"
            if "body" in t or "message" in t:
                self.state.focused_field = "mail_body"
                return "Focused email body"

        if app == "Files":
            if "downloads" in t:
                self.state.files_cwd = "Downloads"
                self._refresh_files_listing()
                return "Navigated to Downloads"
            if "documents" in t:
                self.state.files_cwd = "Documents"
                self._refresh_files_listing()
                return "Navigated to Documents"
            if "desktop" in t:
                self.state.files_cwd = "Desktop"
                self._refresh_files_listing()
                return "Navigated to Desktop"
            if "new folder" in t or "create folder" in t:
                self.state.focused_field = "files_new_folder"
                return "Focused New Folder name input"
            if "rename" in t:
                self.state.focused_field = "files_rename"
                return "Focused Rename input (type 'old_name -> new_name')"
            if "move" in t:
                self.state.focused_field = "files_move"
                return "Focused Move input (type 'filename -> dest_folder')"

        if app == "Clock":
            if "start" in t:
                if self.state.timer_minutes <= 0:
                    return "Error: Set timer duration (> 0 minutes) before clicking Start Timer"
                self.state.timer_running = True
                return f"Started {self.state.timer_minutes}-minute timer"
            if "duration" in t or "minute" in t or "input" in t or "timer" in t:
                self.state.focused_field = "clock_minutes"
                return "Focused timer duration input"

        if app == "Spreadsheet":
            if "calculate" in t or "total" in t or "sum" in t:
                return self._calculate_sheet_total()
            if "save" in t:
                return self._save_spreadsheet()
            if "row" in t or "add" in t or "entry" in t or "cell" in t:
                self.state.focused_field = "sheet_row"
                return "Focused spreadsheet row input (type comma-separated values)"

        if app == "Game":
            if "start" in t or "new round" in t or ("round" in t and "make" not in t):
                if not self.state.game_name:
                    self.state.game_name = "Quick Puzzle Game"
                self.state.game_round_active = True
                return f"Started round in {self.state.game_name}. Click [Make Move Button] to play a move."
            if "move" in t or "play" in t or "tile" in t or "solve" in t:
                if not self.state.game_round_active:
                    return "Error: Click [Start New Round Button] before making a move"
                self.state.game_moves += 1
                self.state.game_score += 10
                return f"Made move #{self.state.game_moves} in {self.state.game_name} (Score: {self.state.game_score})"

        return f"No matching UI control for '{target}' in {app or 'Desktop'}"

    def _refresh_files_listing(self) -> None:
        cwd_dir = self._cwd_path()
        if cwd_dir.is_dir():
            self.state.files_folders = sorted(p.name for p in cwd_dir.iterdir())
        else:
            self.state.files_folders = []

    def _cwd_path(self) -> Path:
        if self.state.files_cwd in ("Home", "", "."):
            return self.state.root_dir
        return self.state.root_dir / self.state.files_cwd

    def _type_text(self, text: str, enter: bool = False) -> str:
        app = self.state.active_app
        fld = self.state.focused_field
        low = text.lower().strip()

        if not app:
            return "Error: Open an application before typing"

        if app == "Spotify":
            if fld != "spotify_search":
                return "Error: Click '[Search Input]' in Spotify before typing."
            q_clean = text.strip()
            self.state.spotify_query = q_clean
            if "speak now" in q_clean.lower():
                self.state.spotify_results = [
                    "Speak Now (Taylor's Version) — Taylor Swift",
                    "Mine (Taylor's Version) — Taylor Swift",
                ]
            else:
                self.state.spotify_results = [f"{q_clean} (Playlist)", f"{q_clean} Mix"]
            # Anti-cheat: searching NEVER starts playback; user must click [Play Button]
            return f"Searched Spotify for '{self.state.spotify_query}'. Click [Play Button] to start playback."

        if app == "Browser":
            if fld not in ("Search Bar", "Address Bar", "browser_search"):
                return "Error: Click '[Search Bar]' in Browser before typing."
            if "youtube.com" in low:
                m_q = re.search(r"[?&](?:q|search_query)=([^&]+)", text)
                if m_q:
                    q = m_q.group(1).replace("+", " ").replace("%20", " ").strip()
                    self.state.browser_url = text.strip()
                    self.state.browser_search_query = q
                    self.state.youtube_query = q
                    self.state.browser_page = "youtube_results"
                    return f"Searched YouTube for '{q}'. Click [Play First Video Button] to play."
                self.state.browser_url = "https://www.youtube.com"
                self.state.browser_page = "youtube_home"
                return "Navigated to YouTube"
            if self.state.browser_page in ("youtube_home", "youtube_results", "youtube_playing"):
                self.state.browser_search_query = text.strip()
                self.state.youtube_query = text.strip()
                self.state.browser_page = "youtube_results"
                # Anti-cheat: searching YouTube NEVER starts playback; must click [Play First Video Button]
                return f"Searched YouTube for '{self.state.youtube_query}'. Click [Play First Video Button] to play."
            if "weather" in low:
                self.state.browser_search_query = text.strip()
                self.state.browser_page = "weather_results"
                return f"Searched weather: {self.state.browser_search_query}"
            self.state.browser_search_query = text.strip()
            self.state.browser_page = "search_results"
            return f"Searched web for '{self.state.browser_search_query}'"

        if app == "Presentation":
            if fld == "pres_title" or (not fld and not self.state.pres_title):
                self.state.pres_title = text.strip()
                self.state.focused_field = ""
                return f"Set presentation title: {self.state.pres_title}"
            if fld == "pres_slide":
                self.state.pres_slides.append(text.strip())
                self.state.focused_field = ""
                return f"Added slide {len(self.state.pres_slides)}: {text.strip()}"
            return "Error: No field focused in Presentation. Click '[Title Input]' or '[Add Slide Button]' before typing."

        if app == "Calendar":
            if fld == "cal_date":
                if not any(ch.isdigit() for ch in text):
                    return f"Error: '{text.strip()}' is not a valid date (enter e.g. '2026-11-17')."
                self.state.cal_date = text.strip()
                self.state.focused_field = ""
                return f"Set calendar date: {self.state.cal_date}"
            if fld == "cal_time":
                self.state.cal_time = text.strip()
                self.state.focused_field = ""
                return f"Set calendar time: {self.state.cal_time}"
            if fld == "cal_duration":
                m = re.search(r"(\d+)", text)
                if not m:
                    return "Error: Duration must be a number of minutes"
                self.state.cal_duration_min = int(m.group(1))
                self.state.focused_field = ""
                return f"Set calendar duration: {self.state.cal_duration_min} minutes"
            if fld == "cal_title":
                self.state.cal_title = text.strip()
                self.state.focused_field = ""
                return f"Set calendar title: {self.state.cal_title}"
            return "Error: No field focused in Calendar. Click '[Event Title Input]', '[Date Input]', '[Time Input]', or '[Duration Input]' before typing."

        if app == "Editor":
            if fld == "editor_filename":
                self.state.editor_filename = text.strip()
                self.state.focused_field = ""
                return f"Set editor filename: {self.state.editor_filename}"
            if fld == "editor_content":
                self.state.editor_content = (
                    f"{self.state.editor_content}\n{text}".strip()
                    if self.state.editor_content
                    else text
                )
                return f"Entered text in Editor ({len(self.state.editor_content)} chars)"
            return "Error: No field focused in Editor. Click '[Filename Input]' or '[Text Area]' before typing."

        if app == "Mail":
            if fld == "mail_to":
                self.state.mail_to = text.strip()
                return f"Set recipient: {self.state.mail_to}"
            if fld == "mail_subject":
                self.state.mail_subject = text.strip()
                return f"Set subject: {self.state.mail_subject}"
            if fld == "mail_body":
                self.state.mail_body = text.strip()
                return f"Set email body ({len(self.state.mail_body)} chars)"
            return "Error: Focus To, Subject, or Body input before typing"

        if app == "Files":
            if fld == "files_new_folder":
                folder_name = text.strip().strip("/")
                if not folder_name:
                    return "Error: Folder name cannot be empty"
                target_dir = self._cwd_path() / folder_name
                target_dir.mkdir(parents=True, exist_ok=True)
                self._refresh_files_listing()
                return f"Created folder {self.state.files_cwd}/{folder_name}"
            if fld == "files_rename":
                if "->" not in text:
                    return "Error: Use 'old_name -> new_name' format"
                old_n, new_n = [p.strip() for p in text.split("->", 1)]
                src = self._cwd_path() / Path(old_n).name
                dst = self._cwd_path() / Path(new_n).name
                if not src.exists():
                    return f"Error: Source file '{old_n}' not found in {self.state.files_cwd}"
                src.rename(dst)
                self._refresh_files_listing()
                return f"Renamed {src.name} to {dst.name}"
            if fld == "files_move":
                if "->" not in text:
                    return "Error: Use 'filename -> dest_folder' format"
                file_n, dest_n = [p.strip() for p in text.split("->", 1)]
                src = self._cwd_path() / Path(file_n).name
                dest_dir = self._cwd_path() / dest_n.strip("/")
                if not src.exists():
                    return f"Error: Source file '{file_n}' not found in {self.state.files_cwd}"
                if not dest_dir.is_dir():
                    return f"Error: Destination folder '{dest_n}' does not exist in {self.state.files_cwd}"
                shutil.move(str(src), str(dest_dir / src.name))
                self._refresh_files_listing()
                return f"Moved {src.name} to {self.state.files_cwd}/{dest_n}"
            return "Error: Click [New Folder Button], [Rename Button], or [Move Button] first"

        if app == "Clock":
            m = re.search(r"(\d+)", text)
            if not m:
                return "Error: Enter numeric minutes for timer"
            self.state.timer_minutes = int(m.group(1))
            if enter and self.state.timer_minutes > 0:
                self.state.timer_running = True
                return f"Started {self.state.timer_minutes}-minute timer"
            return f"Set timer duration to {self.state.timer_minutes} minutes"

        if app == "Spreadsheet":
            parts = [p.strip() for p in text.split(",") if p.strip()]
            if len(parts) < 2:
                return "Error: Enter comma-separated row values (e.g. 'Chair, Office, 250')"
            self.state.sheet_rows.append(parts)
            return f"Added spreadsheet row: {parts}"

        return f"Typed '{text}'"

    def _save_presentation(self) -> str:
        if not self.state.pres_title.strip():
            return "Error: Presentation title is required before saving"
        if not self.state.pres_slides:
            return "Error: Add at least one slide before saving"
        slug = _slugify(self.state.pres_title, "presentation")
        out = self.state.root_dir / "Desktop" / f"{slug}.html"
        html = ["<html><body>", f"<h1>{self.state.pres_title}</h1>"]
        for i, s in enumerate(self.state.pres_slides, 1):
            html.append(f"<section class='slide'><h2>Slide {i}</h2><p>{s}</p></section>")
        html.append("</body></html>")
        out.write_text("\n".join(html), encoding="utf-8")
        self.state.pres_saved_path = str(out)
        return f"Saved {len(self.state.pres_slides)}-slide presentation to {out.name}"

    def _save_calendar_event(self) -> str:
        if not self.state.cal_title.strip():
            return "Error: Calendar event title is required"
        if not self.state.cal_date.strip():
            return "Error: Calendar event date is required"
        if not self.state.cal_time.strip():
            return "Error: Calendar event time is required"
        if self.state.cal_duration_min <= 0:
            return "Error: Calendar event duration (> 0 min) is required"
        slug = _slugify(self.state.cal_title, "event")
        out = self.state.root_dir / "Calendar" / f"{slug}.ics"
        ics = "\n".join([
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "BEGIN:VEVENT",
            f"SUMMARY:{self.state.cal_title}",
            f"X-DATE:{self.state.cal_date}",
            f"X-TIME:{self.state.cal_time}",
            f"DURATION:PT{self.state.cal_duration_min}M",
            "END:VEVENT",
            "END:VCALENDAR",
        ])
        out.write_text(ics, encoding="utf-8")
        self.state.cal_saved_path = str(out)
        return f"Saved calendar event '{self.state.cal_title}' to {out.name}"

    def _save_editor_file(self) -> str:
        fname = self.state.editor_filename.strip()
        if not fname:
            return "Error: Filename must be entered before saving"
        if not self.state.editor_content.strip():
            return "Error: Editor content is empty"
        out = self.state.root_dir / "Desktop" / Path(fname).name
        out.write_text(self.state.editor_content, encoding="utf-8")
        self.state.editor_saved_path = str(out)
        return f"Saved file {out.name}"

    def _save_mail_draft(self) -> str:
        if not self.state.mail_to.strip():
            return "Error: Recipient (To) is required before saving draft"
        if not self.state.mail_subject.strip():
            return "Error: Email subject is required before saving draft"
        if not self.state.mail_body.strip():
            return "Error: Email body is required before saving draft"
        slug = _slugify(self.state.mail_subject, "draft")
        out = self.state.root_dir / "Mail" / "drafts" / f"{slug}.eml"
        eml = "\n".join([
            f"To: {self.state.mail_to}",
            f"Subject: {self.state.mail_subject}",
            "X-Status: Draft",
            "",
            self.state.mail_body,
        ])
        out.write_text(eml, encoding="utf-8")
        self.state.mail_draft_path = str(out)
        return f"Saved draft email '{self.state.mail_subject}' to {out.name}"

    def _calculate_sheet_total(self) -> str:
        total = 0.0
        for row in self.state.sheet_rows:
            if row:
                try:
                    total += float(row[-1])
                except ValueError:
                    pass
        self.state.sheet_total = total
        return f"Calculated spreadsheet total: {total}"

    def _save_spreadsheet(self) -> str:
        if not self.state.sheet_rows:
            return "Error: Spreadsheet has no rows to save"
        out = self.state.root_dir / "Desktop" / "budget.csv"
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(self.state.sheet_headers)
            for row in self.state.sheet_rows:
                writer.writerow(row)
            if self.state.sheet_total is not None:
                writer.writerow(["Total", "", str(self.state.sheet_total)])
        self.state.sheet_path = str(out)
        return f"Saved spreadsheet to {out.name}"

    def execute_action(self, action_call: str) -> str:
        """Parse and execute one `agent.<action>(...)` call against the desktop state."""
        try:
            tree = ast.parse(action_call.strip(), mode="eval")
            call = tree.body
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                return "Invalid action AST"
            method = call.func.attr
            args = [ast.literal_eval(a) for a in call.args]
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg}
        except Exception as exc:
            self.state.last_action_log = f"Parse error: {exc}"
            return self.state.last_action_log

        if method == "open" and args:
            return self.open_app(str(args[0]))
        if method == "click":
            target = str(args[0]) if args else str(kwargs.get("element_description") or kwargs.get("target") or "")
            self.state.last_action_log = self._click_target(target)
            return self.state.last_action_log
        if method == "type":
            if len(args) >= 2:
                self._click_target(str(args[0]))
                text = str(args[1])
            elif args:
                text = str(args[0])
            else:
                text = str(kwargs.get("text", ""))
            enter = bool(kwargs.get("enter", False) or kwargs.get("press_enter", False) or (len(args) >= 4 and args[3]))
            self.state.last_action_log = self._type_text(text, enter=enter)
            return self.state.last_action_log
        if method == "press" and args:
            self.state.last_action_log = f"Pressed {args[0]}"
            return self.state.last_action_log
        if method == "hotkey" and args:
            keys = [str(k).lower() for k in (args[0] if isinstance(args[0], list) else args)]
            if "s" in keys and ("ctrl" in keys or "control" in keys):
                if self.state.active_app == "Editor":
                    self.state.last_action_log = self._save_editor_file()
                    return self.state.last_action_log
                if self.state.active_app == "Presentation":
                    self.state.last_action_log = self._save_presentation()
                    return self.state.last_action_log
                if self.state.active_app == "Mail":
                    self.state.last_action_log = self._save_mail_draft()
                    return self.state.last_action_log
                if self.state.active_app == "Calendar":
                    self.state.last_action_log = self._save_calendar_event()
                    return self.state.last_action_log
                if self.state.active_app == "Spreadsheet":
                    self.state.last_action_log = self._save_spreadsheet()
                    return self.state.last_action_log
            self.state.last_action_log = f"Hotkey {keys}"
            return self.state.last_action_log
        if method == "wait":
            self.state.last_action_log = "Waited"
            return self.state.last_action_log
        if method in ("done", "fail"):
            self.state.last_action_log = f"Agent signaled {method}()"
            return self.state.last_action_log

        self.state.last_action_log = f"Unsupported action: {method}"
        return self.state.last_action_log

    def render_b64(self) -> str:
        """Render current desktop + active window state as a 1024x576 base64 PNG."""
        w, h = self.state.width, self.state.height
        img = Image.new("RGB", (w, h), (26, 32, 46))
        draw = ImageDraw.Draw(img)

        icons = ["Spotify", "Browser", "Presentation", "Calendar", "Editor", "Mail", "Files", "Clock", "[Quick Puzzle Game]"]
        for i, name in enumerate(icons):
            y0 = 14 + i * 56
            draw.rounded_rectangle([12, y0, 130, y0 + 40], radius=6, fill=(52, 64, 88))
            draw.text((18, y0 + 13), name, fill=(235, 240, 250))

        app = self.state.active_app
        if app:
            draw.rounded_rectangle([140, 28, 980, 508], radius=10, fill=(38, 46, 64), outline=(95, 130, 195), width=2)
            draw.rectangle([140, 28, 980, 62], fill=(48, 60, 86))
            draw.text((156, 38), f"Active Window: {app}", fill=(255, 255, 255))

            lines = [f"[Focused Field]: {self.state.focused_field or 'none'}"] + self._window_lines(app)
            for idx, line in enumerate(lines):
                draw.text((164, 78 + idx * 28), line, fill=(225, 232, 245))

        draw.rectangle([0, h - 40, w, h], fill=(16, 20, 30))
        draw.text((16, h - 28), f"Open: {', '.join(self.state.open_windows) or 'None'} | Last: {self.state.last_action_log}", fill=(195, 205, 225))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _window_lines(self, app: str) -> list[str]:
        s = self.state
        if app == "Spotify":
            return [
                f"[Search Input]: {s.spotify_query or '(empty)'}",
                f"[Results]: {', '.join(s.spotify_results) or 'None'}",
                f"[Play Button] | Status: {'PLAYING: ' + s.spotify_track if s.spotify_playing else 'PAUSED'}",
            ]
        if app == "Browser":
            lines = [
                f"[Address Bar]: {s.browser_url}",
                f"[Search Bar]: {s.browser_search_query or '(empty)'}",
                f"[Page]: {s.browser_page}",
            ]
            if s.browser_page not in ("youtube_home", "youtube_results", "youtube_playing"):
                lines.append("[YouTube Tab Button]")
            if s.browser_page == "search_results":
                lines.append("[Open First Result Article Button]")
            if s.browser_page == "article_view":
                lines.append(f"[Article]: {s.browser_article_title}")
            if s.browser_page in ("youtube_home", "youtube_results", "youtube_playing"):
                lines.append(f"[YouTube Player]: {'PLAYING: ' + s.youtube_query if s.youtube_playing else 'IDLE'}")
            if s.browser_page == "youtube_results":
                lines.append("[Play First Video Button]")
            return lines
        if app == "Presentation":
            slide_lines = [f"  {i}: {sl[:64]}" for i, sl in enumerate(s.pres_slides, 1)] or ["  (none)"]
            title_status = f"{s.pres_title} (set)" if s.pres_title else "empty"
            return [
                f"[Title]: {title_status} | [Slides]: {len(s.pres_slides)}",
                f"[Title Input]: {s.pres_title or '(empty)'}",
                f"[Slides ({len(s.pres_slides)})]:",
                *slide_lines,
                "[Add Slide Button]  [Save to Desktop Button]",
                f"[Saved File]: {s.pres_saved_path or 'Not saved'}",
            ]
        if app == "Calendar":
            dur_str = f"{s.cal_duration_min} min" if s.cal_duration_min > 0 else "empty"
            return [
                f"[Title]: {s.cal_title or 'empty'} | [Date]: {s.cal_date or 'empty'} | [Time]: {s.cal_time or 'empty'} | [Duration]: {dur_str}",
                f"[Event Title Input]: {s.cal_title or '(empty)'}",
                f"[Date Input]: {s.cal_date or '(empty)'}",
                f"[Time Input]: {s.cal_time or '(empty)'}",
                f"[Duration Input]: {dur_str}",
                "[Save Event Button]",
                f"[Saved ICS]: {s.cal_saved_path or 'Not saved'}",
            ]
        if app == "Editor":
            return [
                f"[Filename Input]: {s.editor_filename or '(empty)'}",
                f"[Text Area]: {s.editor_content or '(empty)'}",
                "[Save Button]",
                f"[Saved File]: {s.editor_saved_path or 'Not saved'}",
            ]
        if app == "Mail":
            return [
                f"[To Input]: {s.mail_to or '(empty)'}",
                f"[Subject Input]: {s.mail_subject or '(empty)'}",
                f"[Body Input]: {s.mail_body or '(empty)'}",
                f"[Save Draft Button] | Draft: {s.mail_draft_path or 'Not saved'}",
            ]
        if app == "Files":
            self._refresh_files_listing()
            return [
                f"[Current Directory]: {s.files_cwd}",
                f"[Items]: {', '.join(s.files_folders) or '(empty)'}",
                "[Downloads Button]  [Documents Button]  [Desktop Button]",
                "[New Folder Button]  [Rename Button]  [Move Button]",
            ]
        if app == "Clock":
            return [
                f"[Timer Duration Input]: {s.timer_minutes} minutes",
                f"[Start Timer Button] | Status: {'RUNNING' if s.timer_running else 'STOPPED'}",
            ]
        if app == "Spreadsheet":
            return [
                f"[Rows]: {len(s.sheet_rows)} | [Total]: {s.sheet_total}",
                "[Add Row Input]  [Calculate Total Button]  [Save Button]",
                f"[Saved CSV]: {s.sheet_path or 'Not saved'}",
            ]
        if app == "Game":
            return [
                f"[Game]: {s.game_name or 'Quick Puzzle Game'} | [Round Active]: {s.game_round_active} | [Moves]: {s.game_moves} | Score: {s.game_score}",
                "[Start New Round Button]  [Make Move Button]",
            ]
        return [f"Window: {app}"]


def verify_task(task_id: str, env: StatefulDesktopEnv) -> tuple[bool, str]:
    """Strictly verify real post-execution state and filesystem artifacts without cheats."""
    s = env.state

    if task_id in ("task_01_open_spotify",):
        ok = s.active_app == "Spotify" and "Spotify" in s.open_windows
        return ok, f"active_app={s.active_app}, open_windows={s.open_windows}"

    if task_id in ("task_02_play_youtube", "task_11_youtube_tutorial"):
        ok = s.youtube_playing and bool(s.youtube_query.strip())
        if task_id == "task_02_play_youtube":
            ok = ok and "lofi" in s.youtube_query.lower()
        elif task_id == "task_11_youtube_tutorial":
            ok = ok and "python asyncio" in s.youtube_query.lower()
        return ok, f"youtube_playing={s.youtube_playing}, query={s.youtube_query!r}"

    if task_id in ("task_03_create_presentation", "task_08_create_presentation"):
        if len(s.pres_slides) < 3:
            return False, f"Missing slides ({len(s.pres_slides)}/3): add remaining slides before saving"
        if not s.pres_saved_path:
            return False, "Presentation was never saved"
        p = Path(s.pres_saved_path)
        if not p.is_file():
            return False, f"Presentation file missing: {p}"
        text = p.read_text(encoding="utf-8")
        low = text.lower()
        slide_count = text.count("class='slide'")
        has_title = bool(s.pres_title.strip()) and s.pres_title in text
        ok = has_title and slide_count >= 3 and len(s.pres_slides) == slide_count
        if task_id == "task_08_create_presentation":
            ok = ok and all(topic in low for topic in ("goals", "metrics", "rollout"))
        return ok, f"file={p.name}, title={s.pres_title!r}, slides={slide_count}"

    if task_id in ("task_04_add_calendar_event", "task_07_calendar_schedule"):
        if not s.cal_saved_path:
            return False, "Calendar event was never saved"
        p = Path(s.cal_saved_path)
        if not p.is_file():
            return False, f"Calendar .ics missing: {p}"
        text = p.read_text(encoding="utf-8")
        ok = (
            bool(s.cal_title.strip())
            and f"SUMMARY:{s.cal_title}" in text
            and bool(s.cal_date.strip())
            and bool(s.cal_time.strip())
            and s.cal_duration_min > 0
            and f"DURATION:PT{s.cal_duration_min}M" in text
        )
        if task_id == "task_07_calendar_schedule":
            ok = (
                ok
                and s.cal_title == "Architecture Review"
                and s.cal_date == "2026-11-17"
                and s.cal_time == "10:00 AM"
                and s.cal_duration_min == 45
                and "SUMMARY:Architecture Review" in text
                and "X-DATE:2026-11-17" in text
                and "X-TIME:10:00 AM" in text
                and "DURATION:PT45M" in text
            )
        return ok, f"file={p.name}, title={s.cal_title!r}, date={s.cal_date!r}, time={s.cal_time!r}, dur={s.cal_duration_min}"

    if task_id in ("task_05_write_shopping_list", "task_10_draft_report_editor"):
        if not s.editor_saved_path:
            return False, "Editor file was never saved"
        p = Path(s.editor_saved_path)
        if not p.is_file():
            return False, f"Editor file missing: {p}"
        low = p.read_text(encoding="utf-8").lower()
        if task_id == "task_05_write_shopping_list":
            ok = p.name == "shopping_list.txt" and all(item in low for item in ("milk", "eggs", "coffee"))
        else:
            ok = (
                len(low.strip()) >= 20
                and p.name == Path(s.editor_filename).name
                and "q4_notes.txt" not in low
                and ("q4 architecture summary" in low or ("architecture" in low and "latency" in low))
            )
        return ok, f"file={p.name}, bytes={p.stat().st_size}"

    if task_id == "task_06_check_weather":
        ok = s.browser_page == "weather_results" and "weather" in s.browser_search_query.lower()
        return ok, f"browser_page={s.browser_page}, query={s.browser_search_query!r}"

    if task_id == "task_04_browse_web_docs":
        ok = s.browser_page == "article_view" and "asyncio" in s.browser_search_query.lower()
        return ok, f"browser_page={s.browser_page}, query={s.browser_search_query!r}, article={s.browser_article_title!r}"

    if task_id == "task_07_draft_email":
        if not s.mail_draft_path:
            return False, "Draft email was never saved"
        p = Path(s.mail_draft_path)
        if not p.is_file():
            return False, f"Draft .eml missing: {p}"
        text = p.read_text(encoding="utf-8")
        ok = bool(s.mail_to.strip()) and bool(s.mail_subject.strip()) and bool(s.mail_body.strip()) and f"Subject: {s.mail_subject}" in text
        return ok, f"file={p.name}, to={s.mail_to!r}, subject={s.mail_subject!r}"

    if task_id == "task_08_organize_downloads":
        p = s.root_dir / "Downloads" / "Invoices"
        ok = p.is_dir() and s.files_cwd == "Downloads"
        return ok, f"dir_exists={p.is_dir()}, cwd={s.files_cwd!r}"

    if task_id == "task_09_set_pomodoro_timer":
        ok = s.active_app == "Clock" and s.timer_running and s.timer_minutes == 25
        return ok, f"active_app={s.active_app}, running={s.timer_running}, minutes={s.timer_minutes}"

    if task_id in ("task_10_play_spotify_playlist", "task_02_spotify_playback"):
        ok = s.spotify_playing and bool(s.spotify_query.strip())
        q_low = s.spotify_query.lower()
        if task_id == "task_10_play_spotify_playlist":
            ok = ok and "focus flow" in q_low
        elif task_id == "task_02_spotify_playback":
            ok = ok and ("speak now" in q_low or "kendrick lamar" in q_low)
        return ok, f"spotify_playing={s.spotify_playing}, query={s.spotify_query!r}"

    if task_id == "task_20_play_pc_game":
        ok = s.active_app == "Game" and s.game_round_active and s.game_moves >= 1 and s.game_score >= 10
        return ok, f"active_app={s.active_app}, round_active={s.game_round_active}, moves={s.game_moves}, score={s.game_score}"

    return False, f"Unknown task_id: {task_id}"

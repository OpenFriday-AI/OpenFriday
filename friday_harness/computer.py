"""
Friday Harness - Master Computer Facade
======================================
Unified entry point for OS automation, screen perception, device control,
and the 7 core daily user workflows:
1. Checking and managing email (strictly draft-only, never allowing send)
2. Web browsing and searching (tutorials, news, quick answers, documentation)
3. Drafting and editing documents (finding docs, notes, reports, spreadsheets, review)
4. Messaging and team communication (Discord, Microsoft Teams, WhatsApp Web, Slack)
5. Managing files and folders (organizing Downloads, renaming, moving, emptying Trash)
6. Reviewing calendars and to-do lists (schedules, meetings, reminders, ticking tasks)
7. Playing media (Spotify, YouTube, podcasts, ambient sounds, local media players)
"""

import os
import re
import tempfile
import threading
from contextlib import contextmanager
from typing import Optional, Tuple, Dict, Any, List, Union

from .display import DisplayController
from .mouse import MouseController
from .keyboard import KeyboardController
from .clipboard import ClipboardController
from .os_control import OsController
from .terminal import TerminalController
from .files import FileController
from .browser import BrowserController
from .documents import DocumentController
from .media import MediaController
from .safety import SafetyPolicy, _parse_bool


def _clean_media_query(query: str, platform: str = "") -> str:
    """
    Sanitizes a media search query by stripping redundant leading/trailing platform
    noise (e.g. 'speak now on spotify' -> 'speak now', 'python asyncio on youtube'
    -> 'python asyncio', 'in spotify', 'on youtube') while preserving the search phrase.
    """
    s = " ".join(str(query or "").split()).strip()
    if not s:
        return ""
    plat = re.escape(str(platform or "").strip().lower()) if platform else r"(?:spotify|youtube)"
    for _ in range(2):
        # Strip matching surrounding quotes
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            s = s[1:-1].strip()
        # Strip trailing platform phrases like "on spotify", "in youtube", "via spotify web"
        s = re.sub(
            rf"(?:\s+|,\s*)(?:on|in|via|using|from)\s+(?:the\s+)?{plat}(?:\s+(?:web|app|player|music))?\s*$",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        # Strip leading platform phrases like "on spotify: speak now", "in youtube python asyncio"
        s = re.sub(
            rf"^(?:on|in|via|using)\s+(?:the\s+)?{plat}(?:\s+(?:web|app|player|music))?\s*[:,\-]?\s+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return " ".join(s.split()).strip()


class FridayComputer:
    """
    Unified cross-platform harness exposing high-level device control and daily workflows.
    Designed for zero-ceremony execution by local AI assistants.
    """

    def __init__(
        self,
        scaling_preset: str = "720P",
        enable_scaling: bool = True,
        max_output_chars: int = 1200,
        storage_root: Optional[str] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        headless: Optional[bool] = None,
        tool_registry: Optional[Any] = None,
    ):
        self.safety_policy = safety_policy
        self.human_hook = human_hook
        self.headless = headless
        self.tool_registry = tool_registry
        self.enable_scaling = bool(enable_scaling)
        self._active_elements: Dict[int, Any] = {}
        self._policy_tls = threading.local()
        self.clipboard = ClipboardController()
        self.display = DisplayController(target_preset=scaling_preset, enable_scaling=enable_scaling)
        self.mouse = MouseController(display_controller=self.display)
        self.keyboard = KeyboardController(clipboard_controller=self.clipboard)
        self.os = OsController(clipboard_controller=self.clipboard)
        self.terminal = TerminalController(
            max_output_chars=max_output_chars,
            safety_policy=safety_policy,
            human_hook=human_hook,
        )
        self.files = FileController(
            os_controller=self.os,
            safety_policy=safety_policy,
            human_hook=human_hook,
        )
        self.browser = BrowserController(os_controller=self.os)

        from pathlib import Path
        base_store = Path(storage_root).expanduser().resolve() if storage_root else None
        self.storage_root: Optional[str] = str(base_store) if base_store else None
        self.documents = DocumentController(
            default_docs_dir=str(base_store / "documents") if base_store else None,
            default_notes_dir=str(base_store / "notes") if base_store else None,
            os_controller=self.os
        )
        self.media = MediaController(os_controller=self.os)

    @contextmanager
    def _policy_context(
        self,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ):
        """Temporarily binds caller SafetyPolicy/HumanConfirmHook for dispatch_tool without double-prompting."""
        prev = getattr(self._policy_tls, "active", None)
        self._policy_tls.active = (safety_policy, human_hook, context)
        try:
            yield
        finally:
            self._policy_tls.active = prev

    policy_context = _policy_context

    # =========================================================================
    # 1. Checking & Managing Email (NEVER allowing send)
    # =========================================================================

    def check_email(
        self,
        folder: str = "Inbox",
        unread_only: bool = False,
        limit: int = 10
    ) -> Dict[str, Any]:
        """Checks messages in the specified mail folder."""
        return self.email.check_email(folder=folder, unread_only=unread_only, limit=limit)

    def read_email(
        self,
        email_id: Optional[str] = None,
        sender: Optional[str] = None,
        subject: Optional[str] = None
    ) -> Dict[str, Any]:
        """Reads a specific email by ID, sender, or subject (or latest unread)."""
        return self.email.read_email(email_id=email_id, sender=sender, subject=subject)

    def draft_email(
        self,
        to: str,
        subject: str,
        body: str = "",
        cc: str = "",
        open_composer: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Drafts an email to colleagues or friends and saves it locally.
        SAFETY INVARIANT: Never sends the email.
        """
        return self.email.draft_email(
            to=to,
            subject=subject,
            body=body,
            cc=cc,
            open_composer=open_composer,
            **kwargs
        )

    def send_email(self, *args, **kwargs) -> Dict[str, Any]:
        """Hard-blocked by default; allows sending ONLY when allow_send_email=True and human_hook approves."""
        tls_override = getattr(self._policy_tls, "active", None)
        if tls_override is not None:
            tls_policy, tls_hook, _ = tls_override
            if tls_policy is not None and tls_policy.allow_send_email and tls_hook is not None:
                call_kwargs = dict(kwargs)
                for idx, key in enumerate(("to", "subject", "body", "cc")):
                    if idx < len(args) and key not in call_kwargs:
                        call_kwargs[key] = args[idx]
                dec = tls_policy.authorize("send_email", call_kwargs, human_hook=tls_hook)
                if dec.allowed and dec.requires_confirmation:
                    return self.email._send_email_authorized(**call_kwargs)
        return self.email.send_email(*args, **kwargs)

    def sort_email(
        self,
        target_folder: str = "Archive",
        email_id: Optional[str] = None,
        sender: Optional[str] = None,
        subject: Optional[str] = None,
        category: Optional[str] = None
    ) -> Dict[str, Any]:
        """Sorts matching emails into the specified folder."""
        return self.email.sort_email(
            target_folder=target_folder,
            email_id=email_id,
            sender=sender,
            subject=subject,
            category=category
        )

    def delete_spam(self) -> Dict[str, Any]:
        """Deletes/moves all spam messages to Trash."""
        return self.email.delete_spam()

    # =========================================================================
    # 2. Web Browsing & Searching (Tutorials, News, Quick Answers, Docs)
    # =========================================================================

    def search(self, query: str, max_results: int = 5, open_in_browser: bool = True) -> Dict[str, Any]:
        """Performs a web search via the browser controller."""
        return self.browser.search(query=query, max_results=max_results, open_in_browser=open_in_browser)

    def lookup_tutorial(self, topic: str, open_in_browser: bool = True) -> Dict[str, Any]:
        """Looks up step-by-step tutorials for a topic."""
        return self.browser.lookup_tutorial(topic=topic, open_in_browser=open_in_browser)

    def read_news(self, topic: str = "technology", max_items: int = 5, open_in_browser: bool = True) -> Dict[str, Any]:
        """Reads top news headlines for a topic."""
        return self.browser.read_news(topic=topic, max_items=max_items, open_in_browser=open_in_browser)

    def quick_answer(self, question: str, open_in_browser: bool = True) -> Dict[str, Any]:
        """Gets a direct answer to a quick factual or math question."""
        return self.browser.quick_answer(question=question, open_in_browser=open_in_browser)

    def check_documentation(self, topic: str, query: str = "", open_in_browser: bool = True) -> Dict[str, Any]:
        """Checks official documentation for a library, language, or tool."""
        return self.browser.check_documentation(topic=topic, query=query, open_in_browser=open_in_browser)

    def open_url(self, url: str) -> Dict[str, Any]:
        """Opens a URL in the desktop web browser."""
        return self.browser.open(url)

    # =========================================================================
    # 3. Drafting & Editing Documents (Docs, Notes, Reports, Spreadsheets)
    # =========================================================================

    def find_documents(
        self,
        query: str = "",
        doc_type: str = "all",
        base_dir: Optional[str] = None,
        max_results: int = 10
    ) -> Dict[str, Any]:
        """Searches for office documents, PDFs, presentations, spreadsheets, or notes."""
        eff_base = base_dir if base_dir is not None else (self.storage_root or "~")
        return self.documents.find_documents(
            query=query,
            doc_type=doc_type,
            base_dir=eff_base,
            max_results=max_results
        )

    def take_note(
        self,
        title: str,
        content: str,
        tags: Optional[Union[List[str], str]] = None,
        notes_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """Creates or appends a timestamped note."""
        return self.documents.take_note(title=title, content=content, tags=tags, notes_dir=notes_dir)

    def list_notes(self, query: str = "", notes_dir: Optional[str] = None) -> Dict[str, Any]:
        """Lists or searches saved notes."""
        return self.documents.list_notes(query=query, notes_dir=notes_dir)

    def draft_report(
        self,
        title: str,
        content: str = "",
        sections: Optional[Any] = None,
        output_path: Optional[str] = None,
        format: str = "md"
    ) -> Dict[str, Any]:
        """Drafts a structured report in Markdown, HTML, or Text."""
        return self.documents.draft_report(
            title=title,
            content=content,
            sections=sections,
            output_path=output_path,
            format=format
        )

    def create_spreadsheet(
        self,
        path: str,
        headers: Optional[Union[List[str], str]] = None,
        rows: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Creates a CSV/TSV/XLSX spreadsheet compatible with office suites."""
        return self.documents.create_spreadsheet(path=path, headers=headers, rows=rows)

    def update_spreadsheet(
        self,
        path: str,
        append_rows: Optional[Any] = None,
        update_cells: Optional[Any] = None,
        sum_column: Optional[str] = None,
        total_label: str = "Total",
        compute_totals: bool = False,
    ) -> Dict[str, Any]:
        """Updates an existing spreadsheet with appended rows, cell edits, and column totals."""
        return self.documents.update_spreadsheet(
            path=path,
            append_rows=append_rows,
            update_cells=update_cells,
            sum_column=sum_column,
            total_label=total_label,
            compute_totals=compute_totals,
        )

    def create_presentation(
        self,
        path: str,
        title: str,
        slides: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Creates a multi-slide presentation (.html or .md) with explicit slide titles and bullets."""
        return self.documents.create_presentation(path=path, title=title, slides=slides)

    def read_spreadsheet(self, path: str, max_rows: int = 50) -> Dict[str, Any]:
        """Reads headers and rows from a CSV/TSV spreadsheet."""
        return self.documents.read_spreadsheet(path=path, max_rows=max_rows)

    def review_document(self, path: str, open_in_office: bool = True) -> Dict[str, Any]:
        """Extracts preview/summary from a document and optionally opens it in an office suite."""
        return self.documents.review_document(path=path, open_in_office=open_in_office)

    # =========================================================================
    # 4. Messaging & Team Communication (Discord, Teams, WhatsApp Web, Slack)
    # =========================================================================

    def open_communication_channel(self, platform_name: str = "discord", channel: str = "") -> Dict[str, Any]:
        """Opens a messaging or team communication app/channel and focuses window."""
        return self.communications.open_channel(platform_name=platform_name, channel=channel)

    def open_discord(self, channel: str = "") -> Dict[str, Any]:
        """Opens Discord and focuses the window."""
        return self.communications.open_discord(channel=channel)

    def open_teams(self, channel: str = "") -> Dict[str, Any]:
        """Opens Microsoft Teams and focuses the window."""
        return self.communications.open_teams(channel=channel)

    def open_whatsapp(self, contact_or_chat: str = "") -> Dict[str, Any]:
        """Opens WhatsApp Web and focuses the window."""
        return self.communications.open_whatsapp(contact_or_chat=contact_or_chat)

    def open_slack(self, channel: str = "") -> Dict[str, Any]:
        """Opens Slack and focuses the window."""
        return self.communications.open_slack(channel=channel)

    # =========================================================================
    # 5. Managing Files & Folders (Organize Downloads, Rename, Move, Trash)
    # =========================================================================

    def organize_downloads(self, downloads_dir: str = "~/Downloads") -> Dict[str, Any]:
        """Organizes loose files in the Downloads folder into categorized subdirectories."""
        return self.files.organize_downloads(downloads_dir=downloads_dir)

    def rename_file(self, path: str, new_name: str, overwrite: bool = False) -> Dict[str, Any]:
        """Renames a file or document safely."""
        return self.files.rename(path=path, new_name=new_name, overwrite=overwrite)

    def move_file(self, src_path: str, dest_dir_or_path: str, overwrite: bool = False) -> Dict[str, Any]:
        """Moves a file to a structured target directory or destination path."""
        return self.files.move(src_path=src_path, dest_dir_or_path=dest_dir_or_path, overwrite=overwrite)

    def move_to_trash(self, path: str, trash_dir: Optional[str] = None) -> Dict[str, Any]:
        """Moves a file to the OS Trash non-destructively."""
        return self.files.move_to_trash(path=path, trash_dir=trash_dir)

    def empty_trash(self, trash_dir: Optional[str] = None) -> Dict[str, Any]:
        """Safely empties the OS Trash directory without using destructive rm -rf."""
        return self.files.empty_trash(trash_dir=trash_dir)

    def create_folder(self, path: str) -> Dict[str, Any]:
        """Safely creates a directory (including missing parents)."""
        return self.files.create_folder(path=path)

    _FIND_FILES_SKIP_DIRS = frozenset({
        ".git",
        ".venv",
        "test_venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".cache",
        "dist",
        "build",
    })

    def find_files(self, pattern: str = "*", base_dir: Optional[str] = None, max_results: int = 10) -> Dict[str, Any]:
        """
        Finds files matching pattern (e.g. '*.pptx', '*.pdf') sorted by most recently modified.
        Skips heavy vendor/VCS/cache directories to stay fast on large trees.
        """
        import fnmatch
        from pathlib import Path
        try:
            eff_base = base_dir if base_dir is not None else (self.storage_root or "~")
            root = Path(eff_base).expanduser().resolve()
            matches = []
            search_roots = [
                root / "Desktop", root / "Documents", root / "Downloads", root / "Projects", root
            ] if root == Path.home() else [root]

            norm_pattern = (pattern or "*").strip() or "*"
            leaf_pattern = norm_pattern[3:] if norm_pattern.startswith("**/") else norm_pattern
            has_sep = "/" in leaf_pattern

            seen = set()
            for s_root in search_roots:
                if not s_root.is_dir():
                    continue
                try:
                    s_root_str = str(s_root)
                    for dirpath, dirnames, filenames in os.walk(s_root_str):
                        dirnames[:] = [
                            d for d in dirnames
                            if d not in self._FIND_FILES_SKIP_DIRS
                        ]
                        for fname in filenames:
                            full_path = os.path.join(dirpath, fname)
                            if full_path in seen:
                                continue
                            if has_sep:
                                rel_posix = os.path.relpath(full_path, s_root_str).replace(os.sep, "/")
                                matched = fnmatch.fnmatch(rel_posix, leaf_pattern) or fnmatch.fnmatch(rel_posix, norm_pattern)
                            else:
                                matched = fnmatch.fnmatch(fname, leaf_pattern)
                            if matched:
                                seen.add(full_path)
                                try:
                                    mtime = os.path.getmtime(full_path)
                                    matches.append((mtime, full_path))
                                except Exception:
                                    pass
                except Exception:
                    continue

            matches.sort(key=lambda x: x[0], reverse=True)
            top_results = [p for _, p in matches[:max_results]]
            return {
                "success": True,
                "pattern": pattern,
                "count": len(top_results),
                "files": top_results,
                "latest": top_results[0] if top_results else None
            }
        except Exception as e:
            return {"success": False, "pattern": pattern, "error": str(e)}

    def create_file(self, path: str, content: str = "") -> Dict[str, Any]:
        """Creates or writes a file."""
        return self.files.write(path=path, content=content, overwrite=True)

    def write_file(self, path: str, content: str = "", overwrite: bool = True) -> Dict[str, Any]:
        """Writes content to a file."""
        return self.files.write(path=path, content=content, overwrite=overwrite)

    def read_file(self, path: str, start_line: int = 1, end_line: Optional[int] = None) -> Dict[str, Any]:
        """Reads content from a file with bounded lines to preserve context."""
        return self.files.read(path=path, start_line=start_line, end_line=end_line)

    def edit_file(self, path: str, old_str: str, new_str: str) -> Dict[str, Any]:
        """Replaces exact occurrences of old_str with new_str."""
        return self.files.edit(path=path, old_str=old_str, new_str=new_str)

    def append_file(self, path: str, content: str) -> Dict[str, Any]:
        """Appends text to a file."""
        return self.files.append(path=path, content=content)

    def attach_tool_registry(self, tool_registry: Any) -> None:
        """Attaches a ToolRegistry (for core profile validation and MCP tool dispatch)."""
        self.tool_registry = tool_registry

    def search_text(
        self,
        query: str,
        path: str = ".",
        file_pattern: str = "*",
        regex: bool = False,
        case_sensitive: bool = False,
        max_results: int = 25,
    ) -> Dict[str, Any]:
        """Searches text or regex matches across files safely and cross-platform."""
        import fnmatch
        import re as _re
        from pathlib import Path

        if not query:
            return {"success": False, "action": "search_text", "error": "query must not be empty"}

        skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
        root = Path(path or ".").expanduser().resolve()
        if not root.exists():
            return {"success": False, "action": "search_text", "error": f"Path not found: {root}"}

        flags = 0 if case_sensitive else _re.IGNORECASE
        try:
            matcher = _re.compile(query if regex else _re.escape(query), flags)
        except _re.error as exc:
            return {"success": False, "action": "search_text", "error": f"Invalid regex: {exc}"}

        limit = max(1, min(int(max_results or 25), 200))
        matches: List[Dict[str, Any]] = []
        truncated = False

        def _scan_file(fpath: Path) -> None:
            nonlocal truncated
            if truncated:
                return
            try:
                if fpath.stat().st_size > 2 * 1024 * 1024:
                    return
                raw = fpath.read_bytes()
                if b"\x00" in raw[:4096]:
                    return
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                return
            for lineno, line in enumerate(text.splitlines(), start=1):
                if matcher.search(line):
                    matches.append({
                        "path": str(fpath),
                        "line": lineno,
                        "text": line[:240],
                    })
                    if len(matches) >= limit:
                        truncated = True
                        return

        if root.is_file():
            _scan_file(root)
        else:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
                for fname in sorted(filenames):
                    if file_pattern and not fnmatch.fnmatch(fname, file_pattern):
                        continue
                    _scan_file(Path(dirpath) / fname)
                    if truncated:
                        break
                if truncated:
                    break

        return {
            "success": True,
            "action": "search_text",
            "query": query,
            "path": str(root),
            "matches": matches,
            "total_matches": len(matches),
            "truncated": truncated,
        }

    def list_files(self, path: str = ".", pattern: str = "*") -> Dict[str, Any]:
        """Lists files in directory."""
        return self.files.list_dir(path=path, pattern=pattern)

    def organize_files(self, src_dir: str, pattern: str, dest_dir: str) -> Dict[str, Any]:
        """Moves all files matching pattern in src_dir into dest_dir (creating dest_dir if needed)."""
        import shutil
        from pathlib import Path
        try:
            src_path = Path(src_dir).expanduser().resolve()
            dest_path = Path(dest_dir).expanduser().resolve()
            dest_path.mkdir(parents=True, exist_ok=True)
            moved = []
            for item in sorted(src_path.glob(pattern)):
                if item.is_file() and item.parent != dest_path:
                    target = self.files._resolve_collision_safe_path(dest_path, item.name)
                    shutil.move(str(item), str(target))
                    moved.append(item.name)
            return {
                "success": True,
                "action": "organize_files",
                "moved_count": len(moved),
                "files": moved,
                "destination": str(dest_path),
                "message": f"Moved {len(moved)} file(s) matching '{pattern}' to {dest_path}."
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def verify_file(self, path: str, min_bytes: int = 1) -> Dict[str, Any]:
        """Verifies if a file exists on disk and is non-empty."""
        from pathlib import Path
        p = Path(path).expanduser()
        if not p.is_absolute():
            cand = Path.home() / "Desktop" / p
            if cand.is_file():
                p = cand
            else:
                p = Path.cwd() / p

        if p.is_file():
            size = p.stat().st_size
            return {
                "success": size >= min_bytes,
                "exists": True,
                "path": str(p),
                "size_bytes": size
            }
        return {"success": False, "exists": False, "path": str(p), "size_bytes": 0}

    # =========================================================================
    # 6. Reviewing Calendars & To-Do Lists (Schedules, Meetings, Reminders, Tasks)
    # =========================================================================

    def check_schedule(self, date: Optional[str] = None, include_todos: bool = True) -> Dict[str, Any]:
        """Checks the daily calendar schedule, reminders, and to-do items."""
        return self.planner.check_schedule(date=date, include_todos=include_todos)

    def add_meeting(
        self,
        title: str,
        date: str = "",
        start_time: str = "10:00",
        end_time: str = "11:00",
        attendees: Optional[Union[List[str], str]] = None,
        location: str = "",
        description: str = ""
    ) -> Dict[str, Any]:
        """Adds a new meeting to the schedule and exports an .ics calendar event."""
        return self.planner.add_meeting(
            title=title,
            date=date,
            start_time=start_time,
            end_time=end_time,
            attendees=attendees,
            location=location,
            description=description
        )

    def set_reminder(
        self,
        title: str,
        remind_at: str = "",
        priority: str = "normal",
        notify_desktop: bool = True
    ) -> Dict[str, Any]:
        """Sets a reminder and triggers an optional desktop notification."""
        return self.planner.set_reminder(
            title=title,
            remind_at=remind_at,
            priority=priority,
            notify_desktop=notify_desktop
        )

    def list_todos(self, status: str = "all") -> Dict[str, Any]:
        """Lists tasks from the to-do list."""
        return self.planner.list_todos(status=status)

    def add_todo(self, task: str, priority: str = "normal", due_date: str = "") -> Dict[str, Any]:
        """Adds a new task to the to-do list."""
        return self.planner.add_todo(task=task, priority=priority, due_date=due_date)

    def complete_todo(self, task_id_or_query: Union[str, int]) -> Dict[str, Any]:
        """Ticks off a completed task on the to-do list."""
        return self.planner.complete_todo(task_id_or_query=task_id_or_query)

    def tick_todo(self, task_id_or_query: Union[str, int]) -> Dict[str, Any]:
        """Alias for complete_todo."""
        return self.planner.complete_todo(task_id_or_query=task_id_or_query)

    # =========================================================================
    # 7. Playing Media (Spotify, YouTube, Podcasts, Ambient, Local Players)
    # =========================================================================

    def verify_audio(self, query: str = "") -> Dict[str, Any]:
        """Verifies whether sound is currently playing through system audio sinks."""
        from .auditor import DeterministicAuditor
        auditor = DeterministicAuditor()
        rep = auditor.verify_audio_playback(query)
        return {
            "success": rep.passed,
            "playing": rep.passed,
            "reason": rep.reason,
            "verified_facts": rep.verified_facts
        }

    def play_media(self) -> Dict[str, Any]:
        """Resumes or starts media playback via system MPRIS."""
        ok = self.os.play_media()
        return {"success": ok, "action": "play_media"}

    def pause_media(self) -> Dict[str, Any]:
        """Pauses media playback via system MPRIS."""
        ok = self.os.pause_media()
        return {"success": ok, "action": "pause_media"}

    def play_podcast(self, query: str, platform: str = "spotify") -> Dict[str, Any]:
        """Streams a podcast on Spotify or YouTube."""
        return self.media.play_podcast(query=query, platform=platform)

    def play_ambient_sound(self, sound_type: str = "rain", platform: str = "youtube") -> Dict[str, Any]:
        """Streams ambient soundscapes (rain, white noise, lofi, forest, ocean) via YouTube or Spotify."""
        return self.media.play_ambient_sound(sound_type=sound_type, platform=platform)

    def play_local_media(
        self,
        file_or_query: str = "",
        media_dir: str = "~/Music",
        player: str = "auto"
    ) -> Dict[str, Any]:
        """Plays local audio or video files in a local media player (VLC, MPV, Elisa, Rhythmbox)."""
        return self.media.play_local_media(file_or_query=file_or_query, media_dir=media_dir, player=player)

    def _check_mpris_playing(self, query: str = "") -> bool:
        """Read-only MPRIS check for active playback when not running headless."""
        if self.headless:
            return False
        try:
            players = self.os.get_mpris_players()
        except Exception:
            return False
        clean_q = str(query or "").strip().lower()
        for pl in players:
            if str(pl.get("status", "")).strip().lower() != "playing":
                continue
            if not clean_q:
                return True
            meta_blob = f"{pl.get('title', '')} {pl.get('artist', '')} {pl.get('album', '')}".lower()
            if clean_q in meta_blob:
                return True
        return False

    _clean_media_query = staticmethod(_clean_media_query)

    def open_spotify(self, query: str = "", direct_search_url: bool = False) -> Dict[str, Any]:
        """
        Opens Spotify web player (https://open.spotify.com) or native/Flatpak Spotify app.
        When a query is given on a live desktop:
        1. Resolves a direct Spotify artist/track/album/playlist URL & URI when possible
           (falling back cleanly to Spotify search).
        2. If Spotify desktop MPRIS is active, dispatches OpenUri + Play directly via D-Bus/MPRIS.
        3. Otherwise opens the direct/search URL in the browser and reports whether playback
           started via MPRIS or visual GUI handoff is needed.
        """
        import shutil
        import urllib.parse
        import time

        from .media import resolve_spotify_target

        clean_q = _clean_media_query(query, "spotify")
        is_headless = bool(self.headless)
        resolved: Optional[Dict[str, str]] = None
        mpris_dispatched = False

        if clean_q:
            encoded = urllib.parse.quote(clean_q)
            target_url = f"https://open.spotify.com/search/{encoded}"
            spotify_uri = f"spotify:search:{encoded}"
            if not is_headless and not direct_search_url:
                resolved = resolve_spotify_target(clean_q)
                if resolved and resolved.get("url"):
                    target_url = resolved["url"]
                    spotify_uri = resolved.get("uri") or spotify_uri

            # If Spotify desktop MPRIS is already running, drive it directly via OpenUri + Play
            if not is_headless:
                try:
                    players = self.os.get_mpris_players()
                except Exception:
                    players = []
                spotify_mpris = next(
                    (p for p in players if "spotify" in str(p.get("service", "")).lower()),
                    None,
                )
                if spotify_mpris is not None and hasattr(self.os, "mpris_open_uri"):
                    if self.os.mpris_open_uri(spotify_uri, player="spotify"):
                        mpris_dispatched = True
                        if str(spotify_mpris.get("status", "")).strip().lower() != "playing":
                            try:
                                self.os.play_media()
                            except Exception:
                                pass

            if not mpris_dispatched:
                self.browser.open(target_url)
        else:
            target_url = "https://open.spotify.com"
            spotify_uri = "spotify:"
            if not is_headless and not direct_search_url and shutil.which("spotify"):
                self.os.open_app("spotify", auto_focus=False)
            else:
                self.browser.open(target_url)

        if not is_headless:
            time.sleep(3.0)
        focused = self.os.focus_window("spotify")
        audio_playing = self._check_mpris_playing(clean_q)
        if not audio_playing and mpris_dispatched and resolved is not None:
            # Direct URI playback on Spotify desktop may report track title rather than artist query
            audio_playing = self._check_mpris_playing("")

        visual_goal = (
            f"Click the Play button for '{clean_q}'"
            if clean_q
            else "Click the Play button in Spotify"
        )
        res: Dict[str, Any] = {
            "success": True,
            "action": "open_spotify",
            "query": clean_q,
            "url": target_url,
            "uri": spotify_uri,
            "window_focused": focused,
            "playing": audio_playing,
            "url_opened_only": not audio_playing,
            "audio_playing": audio_playing,
            "needs_visual_handoff": bool(clean_q and not audio_playing),
            "target_window": "Spotify",
            "visual_goal": visual_goal,
            "message": (
                f"Playing '{clean_q}' on Spotify."
                if audio_playing and clean_q
                else (
                    f"Opened Spotify for '{clean_q}' ({target_url}) and focused window."
                    if clean_q and resolved
                    else (
                        f"Opened Spotify search for '{clean_q}' and focused window."
                        if clean_q
                        else (
                            "Opened Spotify (https://open.spotify.com) and focused window."
                            if focused
                            else "Opened Spotify (https://open.spotify.com)."
                        )
                    )
                )
            ),
        }
        if resolved:
            res["resolved_kind"] = resolved.get("kind", "")
        return res

    def open_youtube(self, query: str = "") -> Dict[str, Any]:
        """
        Opens YouTube (https://www.youtube.com) or YouTube search results when query is provided.
        Reports whether playback started via MPRIS or visual GUI handoff is needed.
        """
        import urllib.parse
        import time

        clean_q = _clean_media_query(query, "youtube")
        is_headless = bool(self.headless)
        if clean_q:
            encoded = urllib.parse.quote_plus(clean_q)
            target_url = f"https://www.youtube.com/results?search_query={encoded}"
        else:
            target_url = "https://www.youtube.com"
        self.browser.open(target_url)
        if not is_headless:
            time.sleep(3.0)
        focused = self.os.focus_window("youtube")
        audio_playing = self._check_mpris_playing(clean_q)
        return {
            "success": True,
            "action": "open_youtube",
            "query": clean_q,
            "url": target_url,
            "window_focused": focused,
            "url_opened_only": not audio_playing,
            "audio_playing": audio_playing,
            "needs_visual_handoff": bool(clean_q and not audio_playing),
            "message": (
                f"Opened YouTube search for '{clean_q}' and focused window."
                if clean_q
                else ("Opened YouTube and focused window." if focused else "Opened YouTube.")
            ),
        }

    # =========================================================================
    # OS, Vision & Input Primitives
    # =========================================================================

    def focus_window(self, query: str = "") -> Dict[str, Any]:
        """Brings the window matching query to the foreground and focuses input."""
        clean_q = query.strip()
        ok = self.os.focus_window(clean_q)
        return {
            "success": ok,
            "action": "focus_window",
            "query": clean_q,
            "message": f"Window '{clean_q}' focused successfully." if ok else f"Could not focus window '{clean_q}'."
        }

    def take_screenshot(self, save_path: Optional[str] = None) -> Dict[str, Any]:
        """Captures a screenshot of the active desktop canvas."""
        import base64
        b64_data, meta = self.screenshot(return_format="base64")
        out_path = save_path or os.path.join(tempfile.gettempdir(), "friday_screen_capture.jpg")
        try:
            with open(out_path, "wb") as f:
                f.write(base64.b64decode(b64_data))
        except Exception:
            pass
        return {
            "success": True,
            "action": "take_screenshot",
            "path": out_path,
            "base64_image": b64_data,
            "metadata": meta,
            "summary": f"Captured screenshot ({meta.get('scaled_width', 1024)}x{meta.get('scaled_height', 576)})."
        }

    def wait(self, seconds: float = 2.0) -> Dict[str, Any]:
        """Pauses execution for specified seconds to allow UI or page load."""
        import time
        sec = max(0.1, min(float(seconds), 15.0))
        time.sleep(sec)
        return {
            "success": True,
            "action": "wait",
            "duration": sec,
            "summary": f"Waited {sec:.1f}s for UI/page to load."
        }

    def is_app_running(self, app_name: str) -> bool:
        """Checks if an application process is active in the OS."""
        return self.os.is_app_running(app_name)

    def bash(
        self,
        cmd: str,
        *,
        sandbox_config: Optional[Any] = None,
        external_policy_checked: bool = False,
    ) -> Dict[str, Any]:
        """Runs a bash or powershell command safely."""
        return self.terminal.run(
            cmd,
            sandbox_config=sandbox_config,
            external_policy_checked=external_policy_checked,
        )

    def run_command(self, cmd: str) -> Dict[str, Any]:
        """Runs a bash or powershell command safely."""
        return self.terminal.run(cmd)

    # =========================================================================
    # 8. Extended Daily Workflows (Git, Packages, Backups, Image Edit, Calls,
    #    Chat, Timers, Passwords, Shopping, Banking, Gaming)
    # =========================================================================

    def git_status(self, repo_path: Optional[str] = None) -> Dict[str, Any]:
        """Checks git repository status."""
        from pathlib import Path
        if repo_path is not None and str(repo_path).strip():
            return self.daily.git_status(repo_path=str(repo_path))
        if self.storage_root:
            sr = Path(self.storage_root)
            if (sr / ".git").exists():
                return self.daily.git_status(repo_path=str(sr))
            if (sr / "repo" / ".git").exists():
                return self.daily.git_status(repo_path=str(sr / "repo"))
            return {
                "success": False,
                "action": "git_status",
                "error": f"'{sr}' is not a valid git repository (repo_path omitted and neither .git nor repo/.git exists).",
            }
        cwd = Path(".").resolve()
        if (cwd / ".git").exists():
            return self.daily.git_status(repo_path=str(cwd))
        return {
            "success": False,
            "action": "git_status",
            "error": f"'{cwd}' is not a valid git repository (repo_path omitted and no .git directory found).",
        }

    def git_commit(self, repo_path: str, message: str, files: Optional[Union[List[str], str]] = None) -> Dict[str, Any]:
        """Stages and commits changes in a local git repository."""
        return self.daily.git_commit(repo_path=repo_path, message=message, files=files)

    def git_push(self, repo_path: str, remote: str = "origin", branch: Optional[str] = None) -> Dict[str, Any]:
        """Pushes local git commits to a remote repository."""
        return self.daily.git_push(repo_path=repo_path, remote=remote, branch=branch)

    def search_package(self, query: str, ecosystem: str = "python") -> Dict[str, Any]:
        """Searches package metadata without installing."""
        return self.daily.search_package(query=query, ecosystem=ecosystem)

    def download_package(self, package: str, dest_dir: str = "~/Downloads", ecosystem: str = "python") -> Dict[str, Any]:
        """Downloads a package archive into dest_dir without installing."""
        return self.daily.download_package(package=package, dest_dir=dest_dir, ecosystem=ecosystem)

    def install_package(self, package: str, ecosystem: str = "pip") -> Dict[str, Any]:
        """Installs a package in the specified ecosystem."""
        return self.daily.install_package(package=package, ecosystem=ecosystem)

    def backup_files(self, source_dir: str, dest_archive: str, overwrite: bool = False) -> Dict[str, Any]:
        """Creates a verified .tar.gz or .zip backup archive with manifest."""
        return self.daily.backup_files(source_dir=source_dir, dest_archive=dest_archive, overwrite=overwrite)

    def run_system_update(self, manager: str = "apt", dry_run: bool = False) -> Dict[str, Any]:
        """Runs system package manager update/upgrade."""
        return self.daily.run_system_update(manager=manager, dry_run=dry_run)

    def edit_image(
        self,
        source_path: str,
        output_path: str,
        operation: str = "resize",
        width: Optional[int] = None,
        height: Optional[int] = None,
        box: Optional[Any] = None,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Edits an image (resize, crop, grayscale, annotate) using PIL."""
        return self.daily.edit_image(
            source_path=source_path,
            output_path=output_path,
            operation=operation,
            width=width,
            height=height,
            box=box,
            text=text,
        )

    def join_video_call(self, platform: str, meeting_id_or_url: str) -> Dict[str, Any]:
        """Joins a live video call (Zoom, Teams, Meet)."""
        return self.daily.join_video_call(platform=platform, meeting_id_or_url=meeting_id_or_url)

    def send_chat_message(
        self,
        platform: str,
        channel_or_contact: str,
        message: str,
        draft_only: bool = False,
    ) -> Dict[str, Any]:
        """Sends a chat message or saves a safe local draft when draft_only=True."""
        return self.daily.send_chat_message(
            platform=platform,
            channel_or_contact=channel_or_contact,
            message=message,
            draft_only=_parse_bool(draft_only, default=False),
        )

    def set_timer(self, minutes: Union[int, float], label: str = "Timer") -> Dict[str, Any]:
        """Starts a validated timer for the specified minutes."""
        return self.daily.set_timer(minutes=minutes, label=label)

    def lookup_password_entry(self, service: str, store_path: Optional[str] = None) -> Dict[str, Any]:
        """Reads vault entry metadata with masked password."""
        return self.daily.lookup_password_entry(service=service, store_path=store_path)

    def login_account(
        self,
        service: str,
        username: str,
        password: Optional[str] = None,
        url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Logs into an account (HITL gated)."""
        return self.daily.login_account(service=service, username=username, password=password, url=url)

    def compare_prices(
        self,
        query: str,
        sources: Optional[Union[List[str], str]] = None,
        max_results: int = 5,
    ) -> Dict[str, Any]:
        """Compares prices for a product across sources."""
        return self.daily.compare_prices(query=query, sources=sources, max_results=max_results)

    def checkout_order(
        self,
        merchant: str,
        item: str,
        total_amount: Optional[float] = None,
        payment_method: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Completes a shopping checkout order (HITL gated)."""
        return self.daily.checkout_order(
            merchant=merchant,
            item=item,
            total_amount=total_amount,
            payment_method=payment_method,
        )

    def check_bank_balance(self, account: str = "checking", store_path: Optional[str] = None) -> Dict[str, Any]:
        """Checks read-only bank account balance."""
        return self.daily.check_bank_balance(account=account, store_path=store_path)

    def pay_bill(
        self,
        payee: str,
        amount: float,
        account: str = "checking",
        due_date: Optional[str] = None,
        store_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pays a bill from a bank account (HITL gated)."""
        return self.daily.pay_bill(
            payee=payee,
            amount=amount,
            account=account,
            due_date=due_date,
            store_path=store_path,
        )

    def launch_game(self, game_name_or_path: str, args: Optional[List[str]] = None) -> Dict[str, Any]:
        """Launches a local game executable or registered desktop game."""
        return self.daily.launch_game(game_name_or_path=game_name_or_path, args=args)

    # =========================================================================
    # Universal Structured Tool Dispatcher
    # =========================================================================

    def dispatch_tool(self, tool_name: str, **kwargs) -> Dict[str, Any]:
        """
        Universal tool execution endpoint for XML, JSON, and Python function calls
        across all 20 daily user workflows and GUI/OS primitives.
        Enforces SafetyPolicy fail-closed authorization on every call.
        """
        raw_name = tool_name.strip()
        if raw_name.startswith("computer."):
            raw_name = raw_name[len("computer."):]
        elif raw_name.startswith("agent."):
            raw_name = raw_name[len("agent."):]
        name = raw_name.lower().replace("-", "_")

        tls_override = getattr(self._policy_tls, "active", None)
        if tls_override is not None:
            tls_policy, tls_hook, tls_ctx = tls_override
            active_policy = tls_policy if tls_policy is not None else (self.safety_policy or SafetyPolicy())
            active_hook = tls_hook if tls_hook is not None else self.human_hook
            active_ctx = tls_ctx
        else:
            active_policy = self.safety_policy if self.safety_policy is not None else SafetyPolicy()
            active_hook = self.human_hook
            active_ctx = None

        auth_args = dict(kwargs)
        if name in ("bash", "run_command", "terminal", "shell", "exec", "run_bash_command", "bash_command") and "command" not in auth_args:
            if "cmd" in auth_args:
                auth_args["command"] = auth_args["cmd"]
            elif auth_args:
                auth_args["command"] = list(auth_args.values())[0]

        reg_spec = self.tool_registry.get(name) if self.tool_registry is not None else None
        policy_ctx = dict(active_ctx) if isinstance(active_ctx, dict) else {}
        if reg_spec is not None and "tool_risk_tier" not in policy_ctx:
            policy_ctx["tool_risk_tier"] = reg_spec.risk_tier

        external_checked = bool(policy_ctx.get("external_policy_checked", False))
        if external_checked:
            # Runtime PolicyBroker is the single approval authority; still enforce
            # unconditional catastrophic bash blocking without double-prompting.
            if name in ("bash", "run_command", "terminal", "shell", "exec", "run_bash_command", "bash_command"):
                is_cat, cat_reason = SafetyPolicy.is_catastrophic_bash(str(auth_args.get("command") or ""))
                if is_cat:
                    return {
                        "success": False,
                        "action": name,
                        "error": f"Blocked by safety policy: {cat_reason}",
                        "blocked_by_policy": True,
                        "requires_confirmation": False,
                        "risk_tier": "destructive_local",
                    }
            decision = None
        else:
            decision = active_policy.authorize(
                name,
                auth_args,
                human_hook=active_hook,
                context=policy_ctx or None,
            )
            if not decision.allowed:
                return {
                    "success": False,
                    "action": name,
                    "error": decision.reason,
                    "blocked_by_policy": decision.blocked_by_policy,
                    "requires_confirmation": decision.requires_confirmation,
                    "risk_tier": decision.tier.value,
                }

        # --- 0. Handler-backed ToolRegistry tools (e.g. MCP servers & plugins) ---
        if reg_spec is not None and reg_spec.handler is not None:
            return self.tool_registry.execute_registered(name, kwargs)

        # --- 1. Email tools (draft-only by default; send allowed only with allow_send_email + human_hook) ---
        if name in ("send_email", "email.send", "email_send", "mail_send", "deliver_email", "dispatch_email"):
            if active_policy.allow_send_email and (
                external_checked or (decision is not None and decision.allowed and decision.requires_confirmation)
            ):
                return self.email._send_email_authorized(**kwargs)
            return self.send_email(**kwargs)

        elif name in ("check_email", "email.check", "list_emails", "get_emails", "check_inbox", "check_mail") or (
            name == "email"
            and not any(kwargs.get(k) for k in ("to", "subject", "body"))
            and any(k in kwargs for k in ("folder", "filter", "query", "unread_only", "limit"))
        ):
            folder = kwargs.get("folder") or kwargs.get("query") or "Inbox"
            unread_only = _parse_bool(kwargs.get("unread_only"), default=False) or str(kwargs.get("filter", "")).strip().lower() == "unread"
            limit = int(kwargs.get("limit", 10))
            return self.check_email(folder=str(folder), unread_only=unread_only, limit=limit)

        elif name in ("read_email", "email.read", "open_email_message", "view_email"):
            email_id = kwargs.get("email_id") or kwargs.get("id")
            sender = kwargs.get("sender") or kwargs.get("from")
            subject = kwargs.get("subject") or kwargs.get("query")
            if not email_id and subject and str(subject).startswith(("msg_", "email_", "id_")):
                email_id = subject
                subject = None
            return self.read_email(
                email_id=str(email_id) if email_id else None,
                sender=str(sender) if sender else None,
                subject=str(subject) if subject else None
            )

        elif name in ("draft_email", "email.draft", "compose_email", "write_email", "create_email_draft"):
            to_addr = kwargs.get("to") or kwargs.get("recipient") or kwargs.get("colleague") or kwargs.get("friend") or ""
            subject = kwargs.get("subject") or kwargs.get("title") or "(No Subject)"
            body = kwargs.get("body") or kwargs.get("content") or kwargs.get("message") or kwargs.get("text") or kwargs.get("query") or ""
            cc = kwargs.get("cc") or ""
            open_comp = False if self.headless else _parse_bool(kwargs.get("open_composer"), default=True)
            extra = {k: v for k, v in kwargs.items() if k in ("send", "auto_send", "deliver")}
            return self.draft_email(to=str(to_addr), subject=str(subject), body=str(body), cc=str(cc), open_composer=open_comp, **extra)

        elif name in ("sort_email", "email.sort", "move_email", "organize_email", "sort_mail"):
            target_folder = kwargs.get("target_folder") or kwargs.get("folder") or kwargs.get("destination") or (kwargs.get("query") if "subject" not in kwargs else None) or "Archive"
            email_id = kwargs.get("email_id") or kwargs.get("id")
            sender = kwargs.get("sender") or kwargs.get("from")
            subject = kwargs.get("subject")
            category = kwargs.get("category")
            return self.sort_email(
                target_folder=str(target_folder),
                email_id=str(email_id) if email_id else None,
                sender=str(sender) if sender else None,
                subject=str(subject) if subject else None,
                category=str(category) if category else None
            )

        elif name in ("delete_spam", "email.delete_spam", "clean_spam", "clear_spam", "purge_spam"):
            return self.delete_spam()

        # --- 2. Web Browsing & Searching tools ---
        elif name in ("browser.search", "browser_search", "search", "web_search"):
            query = kwargs.get("query") or kwargs.get("q") or kwargs.get("search_query") or ""
            if not query and kwargs:
                query = list(kwargs.values())[0]
            max_r = int(kwargs.get("max_results", 5))
            open_b = _parse_bool(kwargs.get("open_in_browser"), default=True)
            return self.browser.search(query=str(query), max_results=max_r, open_in_browser=open_b)

        elif name in ("lookup_tutorial", "search_tutorials", "search_tutorial", "find_tutorial", "browser.lookup_tutorial"):
            topic = kwargs.get("topic") or kwargs.get("query") or kwargs.get("q") or ""
            if not topic and kwargs:
                topic = list(kwargs.values())[0]
            open_b = _parse_bool(kwargs.get("open_in_browser"), default=True)
            return self.lookup_tutorial(topic=str(topic), open_in_browser=open_b)

        elif name in ("read_news", "get_news", "check_news", "search_news", "browser.read_news"):
            topic = kwargs.get("topic") or kwargs.get("query") or kwargs.get("category") or "technology"
            max_items = int(kwargs.get("max_items", 5))
            open_b = _parse_bool(kwargs.get("open_in_browser"), default=True)
            return self.read_news(topic=str(topic), max_items=max_items, open_in_browser=open_b)

        elif name in ("quick_answer", "ask_question", "instant_answer", "browser.quick_answer"):
            question = kwargs.get("question") or kwargs.get("query") or kwargs.get("q") or ""
            if not question and kwargs:
                question = list(kwargs.values())[0]
            open_b = _parse_bool(kwargs.get("open_in_browser"), default=True)
            return self.quick_answer(question=str(question), open_in_browser=open_b)

        elif name in ("check_documentation", "check_docs", "search_docs", "lookup_docs", "browser.check_documentation"):
            topic = kwargs.get("topic") or kwargs.get("library") or kwargs.get("language") or kwargs.get("query") or ""
            query = kwargs.get("query") or kwargs.get("q") or ""
            if topic == query:
                query = ""
            open_b = _parse_bool(kwargs.get("open_in_browser"), default=True)
            return self.check_documentation(topic=str(topic), query=str(query), open_in_browser=open_b)

        elif name in ("browser.open", "browser_open", "open_url", "browse"):
            url = kwargs.get("url") or kwargs.get("link") or ""
            if not url and kwargs:
                url = list(kwargs.values())[0]
            return self.browser.open(str(url))

        elif name in ("browser.get_content", "get_web_content"):
            url = kwargs.get("url") or kwargs.get("link") or ""
            return self.browser.get_content(str(url))

        # --- 3. Documents, Notes, Reports & Spreadsheets ---
        elif name in ("find_documents", "search_documents", "documents.find"):
            query = kwargs.get("query") or kwargs.get("pattern") or ""
            doc_type = kwargs.get("doc_type") or kwargs.get("type") or "all"
            base_dir = kwargs.get("base_dir") or kwargs.get("directory") or kwargs.get("path") or self.storage_root or "~"
            return self.find_documents(query=str(query), doc_type=str(doc_type), base_dir=str(base_dir))

        elif name in ("take_note", "create_note", "add_note", "save_note", "documents.take_note"):
            title = kwargs.get("title") or kwargs.get("name") or "Quick Note"
            content = kwargs.get("content") or kwargs.get("text") or kwargs.get("body") or kwargs.get("note") or ""
            tags = kwargs.get("tags")
            notes_dir = kwargs.get("notes_dir")
            return self.take_note(title=str(title), content=str(content), tags=tags, notes_dir=notes_dir)

        elif name in ("list_notes", "read_notes", "get_notes", "documents.list_notes"):
            query = kwargs.get("query") or ""
            notes_dir = kwargs.get("notes_dir")
            return self.list_notes(query=str(query), notes_dir=notes_dir)

        elif name in ("draft_report", "create_report", "write_report", "documents.draft_report"):
            title = kwargs.get("title") or kwargs.get("name") or "Report"
            content = kwargs.get("content") or kwargs.get("summary") or kwargs.get("body") or kwargs.get("text") or ""
            sections = kwargs.get("sections")
            output_path = kwargs.get("output_path") or kwargs.get("path")
            fmt = kwargs.get("format") or "md"
            return self.draft_report(
                title=str(title),
                content=str(content),
                sections=sections,
                output_path=str(output_path) if output_path else None,
                format=str(fmt)
            )

        elif name in ("create_spreadsheet", "write_spreadsheet", "make_spreadsheet", "documents.create_spreadsheet"):
            path = kwargs.get("path") or kwargs.get("filename") or kwargs.get("file_path") or "spreadsheet.csv"
            headers = kwargs.get("headers") or kwargs.get("columns")
            rows = kwargs.get("rows") or kwargs.get("data")
            return self.create_spreadsheet(path=str(path), headers=headers, rows=rows)

        elif name in ("update_spreadsheet", "documents.update_spreadsheet"):
            path = kwargs.get("path") or kwargs.get("filename") or kwargs.get("file_path") or ""
            return self.update_spreadsheet(
                path=str(path),
                append_rows=kwargs.get("append_rows") or kwargs.get("rows"),
                update_cells=kwargs.get("update_cells"),
                sum_column=kwargs.get("sum_column"),
                total_label=str(kwargs.get("total_label") or "Total"),
                compute_totals=_parse_bool(kwargs.get("compute_totals"), default=False),
            )

        elif name in ("create_presentation", "make_presentation", "documents.create_presentation"):
            path = kwargs.get("path") or kwargs.get("output_path") or kwargs.get("filename") or "presentation.html"
            title = kwargs.get("title") or kwargs.get("name") or "Presentation"
            slides = kwargs.get("slides")
            return self.create_presentation(path=str(path), title=str(title), slides=slides)

        elif name in ("read_spreadsheet", "view_spreadsheet", "documents.read_spreadsheet"):
            path = kwargs.get("path") or kwargs.get("file_path") or ""
            if not path and kwargs:
                path = list(kwargs.values())[0]
            return self.read_spreadsheet(path=str(path))

        elif name in ("review_document", "inspect_document", "open_document", "documents.review_document"):
            path = kwargs.get("path") or kwargs.get("file_path") or kwargs.get("document") or ""
            if not path and kwargs:
                path = list(kwargs.values())[0]
            open_office = _parse_bool(kwargs.get("open_in_office"), default=True)
            return self.review_document(path=str(path), open_in_office=open_office)

        # --- 4. Messaging & Team Communication ---
        elif name in ("open_discord", "discord", "launch_discord"):
            ch = kwargs.get("channel") or kwargs.get("query") or ""
            return self.open_discord(channel=str(ch))

        elif name in ("open_teams", "teams", "microsoft_teams", "launch_teams"):
            ch = kwargs.get("channel") or kwargs.get("query") or ""
            return self.open_teams(channel=str(ch))

        elif name in ("open_whatsapp", "whatsapp", "whatsapp_web", "launch_whatsapp"):
            chat = kwargs.get("contact_or_chat") or kwargs.get("contact") or kwargs.get("chat") or kwargs.get("query") or ""
            return self.open_whatsapp(contact_or_chat=str(chat))

        elif name in ("open_slack", "slack", "launch_slack"):
            ch = kwargs.get("channel") or kwargs.get("query") or ""
            return self.open_slack(channel=str(ch))

        elif name in ("open_communication_channel", "open_communication", "open_channel", "open_chat"):
            plat = kwargs.get("platform") or kwargs.get("platform_name") or kwargs.get("app") or kwargs.get("query") or "discord"
            ch = kwargs.get("channel") or ""
            return self.open_communication_channel(platform_name=str(plat), channel=str(ch))

        # --- 5. File & Folder Management ---
        elif name in ("search_text", "grep"):
            query = kwargs.get("query") or kwargs.get("pattern") or ""
            target_path = kwargs.get("path") or kwargs.get("base_dir") or kwargs.get("directory") or self.storage_root or "."
            file_pattern = kwargs.get("file_pattern") or kwargs.get("glob") or "*"
            return self.search_text(
                query=str(query),
                path=str(target_path),
                file_pattern=str(file_pattern),
                regex=_parse_bool(kwargs.get("regex"), default=False),
                case_sensitive=_parse_bool(kwargs.get("case_sensitive"), default=False),
                max_results=int(kwargs.get("max_results", 25)),
            )

        elif name in ("find_files", "search_files", "find_file"):
            pattern = kwargs.get("pattern") or kwargs.get("query") or "*"
            base_dir = kwargs.get("base_dir") or kwargs.get("directory") or kwargs.get("path") or self.storage_root or "~"
            return self.find_files(pattern=pattern, base_dir=base_dir)

        elif name in ("organize_downloads", "clean_downloads", "sort_downloads"):
            dl_dir = kwargs.get("downloads_dir") or kwargs.get("path") or kwargs.get("query") or "~/Downloads"
            return self.organize_downloads(downloads_dir=str(dl_dir))

        elif name in ("rename_file", "rename_document", "rename"):
            path = kwargs.get("path") or kwargs.get("old_path") or kwargs.get("src_path") or kwargs.get("file_path") or ""
            new_name = (
                kwargs.get("new_name")
                or kwargs.get("new_str")
                or kwargs.get("dest_name")
                or kwargs.get("new_path")
                or kwargs.get("target")
                or ""
            )
            overwrite = _parse_bool(kwargs.get("overwrite"), default=False)
            return self.rename_file(path=str(path), new_name=str(new_name), overwrite=overwrite)

        elif name in ("move_file", "move_document", "move_to_dir") or (
            name == "move"
            and any(
                k in kwargs
                for k in (
                    "path", "src_path", "source", "src",
                    "dest_dir", "dest_dir_or_path", "dest_path", "dest", "destination", "target_dir",
                )
            )
        ):
            src_path = (
                kwargs.get("src_path")
                or kwargs.get("path")
                or kwargs.get("source")
                or kwargs.get("src")
                or kwargs.get("file_path")
                or ""
            )
            dest_dir = (
                kwargs.get("dest_dir")
                or kwargs.get("dest_dir_or_path")
                or kwargs.get("dest_path")
                or kwargs.get("dest")
                or kwargs.get("destination")
                or kwargs.get("target_dir")
                or kwargs.get("target")
                or ""
            )
            overwrite = _parse_bool(kwargs.get("overwrite"), default=False)
            return self.move_file(src_path=str(src_path), dest_dir_or_path=str(dest_dir), overwrite=overwrite)

        elif name in ("move_to_trash", "trash_file", "delete_to_trash"):
            path = kwargs.get("path") or kwargs.get("file_path") or kwargs.get("query") or ""
            trash_dir = kwargs.get("trash_dir")
            return self.move_to_trash(path=str(path), trash_dir=trash_dir)

        elif name in ("empty_trash", "clear_trash", "clean_trash"):
            trash_dir = kwargs.get("trash_dir") or kwargs.get("path") or kwargs.get("query")
            return self.empty_trash(trash_dir=trash_dir)

        elif name in ("create_folder", "mkdir", "make_dir"):
            path = kwargs.get("path") or kwargs.get("folder_path") or kwargs.get("dir") or ""
            return self.create_folder(path=str(path))

        elif name in ("organize_files", "move_files"):
            src_dir = kwargs.get("src_dir") or kwargs.get("path") or "."
            pattern = kwargs.get("pattern", "*")
            dest_dir = kwargs.get("dest_dir") or kwargs.get("destination") or ""
            return self.organize_files(str(src_dir), str(pattern), str(dest_dir))

        elif name in ("create_file", "write_file"):
            path = kwargs.get("path") or kwargs.get("file_path") or kwargs.get("filename") or ""
            content = (
                kwargs.get("content") or kwargs.get("file_text") or kwargs.get("text") or
                kwargs.get("html") or kwargs.get("code") or kwargs.get("body") or ""
            )
            if not path:
                for k, v in kwargs.items():
                    if k not in ("content", "file_text", "text", "html", "code", "body") and isinstance(v, str):
                        path = v
                        break
            if not content:
                for k, v in kwargs.items():
                    if k != "path" and isinstance(v, str) and v != path:
                        content = v
                        break
            return self.write_file(str(path), str(content))

        elif name in ("edit_file", "str_replace", "replace"):
            path = kwargs.get("path") or kwargs.get("file_path") or ""
            old_str = kwargs.get("old_str") or kwargs.get("target") or kwargs.get("original_text") or ""
            new_str = kwargs.get("new_str") or kwargs.get("replacement") or kwargs.get("replacement_text") or ""
            return self.edit_file(str(path), str(old_str), str(new_str))

        elif name in ("read_file", "view_file", "cat"):
            path = kwargs.get("path") or kwargs.get("file_path") or ""
            if not path and kwargs:
                path = list(kwargs.values())[0]
            start_l = int(kwargs.get("start_line", 1))
            end_l = kwargs.get("end_line")
            if end_l is not None:
                end_l = int(end_l)
            return self.read_file(str(path), start_line=start_l, end_line=end_l)

        elif name in ("list_files", "list_dir", "ls"):
            path = kwargs.get("path", ".")
            pattern = kwargs.get("pattern", "*")
            return self.list_files(str(path), pattern=str(pattern))

        # --- 6. Calendar, Schedule, Reminders & To-Do List ---
        elif name in ("check_schedule", "get_schedule", "review_calendar", "check_calendar", "list_events"):
            date = kwargs.get("date") or kwargs.get("day")
            inc_todos = _parse_bool(kwargs.get("include_todos"), default=True)
            return self.check_schedule(date=str(date) if date else None, include_todos=inc_todos)

        elif name in ("add_meeting", "schedule_meeting", "create_meeting", "add_event"):
            title = kwargs.get("title") or kwargs.get("subject") or kwargs.get("name") or kwargs.get("query") or "Meeting"
            date = kwargs.get("date") or kwargs.get("day") or ""
            start_t = kwargs.get("start_time") or kwargs.get("time") or "10:00"
            end_t = kwargs.get("end_time") or "11:00"
            attendees = kwargs.get("attendees")
            location = kwargs.get("location") or kwargs.get("room") or ""
            desc = kwargs.get("description") or kwargs.get("notes") or ""
            return self.add_meeting(
                title=str(title),
                date=str(date),
                start_time=str(start_t),
                end_time=str(end_t),
                attendees=attendees,
                location=str(location),
                description=str(desc)
            )

        elif name in ("set_reminder", "add_reminder", "create_reminder", "remind_me"):
            title = kwargs.get("title") or kwargs.get("message") or kwargs.get("text") or kwargs.get("query") or ""
            remind_at = kwargs.get("remind_at") or kwargs.get("time") or kwargs.get("when") or ""
            priority = kwargs.get("priority") or "normal"
            notify_d = _parse_bool(kwargs.get("notify_desktop"), default=True)
            return self.set_reminder(title=str(title), remind_at=str(remind_at), priority=str(priority), notify_desktop=notify_d)

        elif name in ("list_todos", "get_todos", "check_todos", "review_todos"):
            status = kwargs.get("status") or "all"
            return self.list_todos(status=str(status))

        elif name in ("add_todo", "create_todo", "add_task", "new_todo"):
            task = kwargs.get("task") or kwargs.get("title") or kwargs.get("text") or kwargs.get("query") or ""
            priority = kwargs.get("priority") or "normal"
            due_date = kwargs.get("due_date") or kwargs.get("date") or ""
            return self.add_todo(task=str(task), priority=str(priority), due_date=str(due_date))

        elif name in ("complete_todo", "tick_todo", "finish_todo", "check_off_task", "mark_todo_done"):
            target = kwargs.get("task_id_or_query") or kwargs.get("task_id") or kwargs.get("id") or kwargs.get("task") or kwargs.get("query") or ""
            if not target and kwargs:
                target = list(kwargs.values())[0]
            return self.complete_todo(task_id_or_query=target)

        # --- 7. Media Playback (Spotify, YouTube, Podcasts, Ambient, Local) ---
        elif name in ("open_spotify", "spotify", "play_spotify", "search_spotify"):
            q = kwargs.get("query") or kwargs.get("q") or kwargs.get("track") or kwargs.get("playlist") or ""
            return self.open_spotify(str(q))

        elif name in ("open_youtube", "youtube", "play_youtube", "search_youtube"):
            q = kwargs.get("query") or kwargs.get("q") or ""
            return self.open_youtube(str(q))

        elif name in ("play_podcast", "stream_podcast", "open_podcast"):
            q = kwargs.get("query") or kwargs.get("topic") or kwargs.get("podcast") or ""
            plat = kwargs.get("platform") or "spotify"
            return self.play_podcast(query=str(q), platform=str(plat))

        elif name in ("play_ambient_sound", "stream_ambient", "play_ambient", "ambient_sound"):
            sound = kwargs.get("sound_type") or kwargs.get("sound") or kwargs.get("query") or "rain"
            plat = kwargs.get("platform") or "youtube"
            return self.play_ambient_sound(sound_type=str(sound), platform=str(plat))

        elif name in ("play_local_media", "open_media_player", "play_local_music", "play_local"):
            q = kwargs.get("file_or_query") or kwargs.get("path") or kwargs.get("file") or kwargs.get("query") or ""
            m_dir = kwargs.get("media_dir") or "~/Music"
            player = kwargs.get("player") or "auto"
            return self.play_local_media(file_or_query=str(q), media_dir=str(m_dir), player=str(player))

        elif name in ("verify_audio_playback", "verify_audio", "check_audio", "check_sound", "verify_sound", "is_playing"):
            q = kwargs.get("query") or kwargs.get("media") or kwargs.get("expected") or ""
            return self.verify_audio(str(q))

        elif name in ("play_media", "resume_media", "unpause", "play_audio"):
            return self.play_media()

        elif name in ("pause_media", "pause_audio"):
            return self.pause_media()

        # --- Bash / Terminal ---
        elif name in ("bash", "run_command", "terminal", "shell", "exec", "run_bash_command", "bash_command"):
            cmd = kwargs.get("command") or kwargs.get("cmd") or ""
            if not cmd and kwargs:
                cmd = list(kwargs.values())[0]
            return self.bash(
                str(cmd),
                sandbox_config=policy_ctx.get("sandbox_config"),
                external_policy_checked=external_checked,
            )

        # --- GUI / Desktop Primitives ---
        elif name == "click":
            x = kwargs.get("x")
            y = kwargs.get("y")
            button = kwargs.get("button", "left")
            clicks = max(1, int(kwargs.get("clicks", 1) or 1))
            action = str(kwargs.get("action", "click") or "click")
            modifier = str(kwargs.get("modifier", "none") or "none")
            from_model = not bool(policy_ctx.get("coordinates_already_scaled", False))
            self.click(
                x=x,
                y=y,
                button=button,
                clicks=clicks,
                from_model_coords=from_model,
                action=action,
                modifier=modifier,
            )
            return {"success": True, "action": f"Clicked ({button}, {action}, mod={modifier}, x{clicks}) at ({x}, {y})"}

        elif name == "double_click":
            x = kwargs.get("x")
            y = kwargs.get("y")
            from_model = not bool(policy_ctx.get("coordinates_already_scaled", False))
            self.double_click(x=x, y=y, from_model_coords=from_model)
            return {"success": True, "action": f"Double-clicked at ({x}, {y})"}

        elif name == "right_click":
            x = kwargs.get("x")
            y = kwargs.get("y")
            from_model = not bool(policy_ctx.get("coordinates_already_scaled", False))
            self.right_click(x=x, y=y, from_model_coords=from_model)
            return {"success": True, "action": f"Right-clicked at ({x}, {y})"}

        elif name == "drag":
            from_x = kwargs.get("from_x")
            from_y = kwargs.get("from_y")
            to_x = int(kwargs.get("to_x", kwargs.get("x", 0)))
            to_y = int(kwargs.get("to_y", kwargs.get("y", 0)))
            button = kwargs.get("button", "left")
            modifier = str(kwargs.get("modifier", "none") or "none")
            from_model = not bool(policy_ctx.get("coordinates_already_scaled", False))
            self.drag(
                to_x=to_x,
                to_y=to_y,
                button=button,
                from_model_coords=from_model,
                from_x=int(from_x) if from_x is not None else None,
                from_y=int(from_y) if from_y is not None else None,
                modifier=modifier,
            )
            return {"success": True, "action": f"Dragged ({button}, mod={modifier}) from ({from_x}, {from_y}) to ({to_x}, {to_y})"}

        elif name == "move_mouse":
            x = int(kwargs.get("x", 0))
            y = int(kwargs.get("y", 0))
            from_model = not bool(policy_ctx.get("coordinates_already_scaled", False))
            phys_x, phys_y = self.mouse.move(x=x, y=y, from_model_coords=from_model)
            return {"success": True, "action": "move_mouse", "physical_coords": (phys_x, phys_y)}

        elif name == "key_hold":
            key = str(kwargs.get("key") or "space")
            duration_ms = int(kwargs.get("duration_ms", 300) or 300)
            return self.key_hold(key=key, duration_ms=duration_ms)

        elif name == "click_element":
            eid = kwargs.get("element_id") if kwargs.get("element_id") is not None else kwargs.get("id")
            return self.click_element(eid)

        elif name == "double_click_element":
            eid = kwargs.get("element_id") if kwargs.get("element_id") is not None else kwargs.get("id")
            return self.double_click_element(eid)

        elif name == "type_into_element":
            eid = kwargs.get("element_id") if kwargs.get("element_id") is not None else kwargs.get("id")
            text = str(kwargs.get("text") or kwargs.get("query") or "")
            enter = _parse_bool(kwargs.get("enter"), default=False)
            return self.type_into_element(eid, text, enter=enter)

        elif name == "move":
            if "x" not in kwargs and "y" not in kwargs:
                return {
                    "success": False,
                    "action": "move",
                    "error": "move requires either (x, y) coordinates or file path/destination arguments.",
                }
            x = int(kwargs.get("x", 0))
            y = int(kwargs.get("y", 0))
            phys_x, phys_y = self.move(x=x, y=y)
            return {
                "success": True,
                "action": "move",
                "model_coords": (x, y),
                "physical_coords": (phys_x, phys_y),
                "summary": f"Moved cursor to ({x}, {y}) -> physical ({phys_x}, {phys_y})"
            }

        elif name == "scroll":
            clicks = int(kwargs.get("clicks", 0) or 0)
            dx = int(kwargs.get("dx", 0) or 0)
            dy = int(kwargs.get("dy", 0) or 0)
            axis = str(kwargs.get("axis", "vertical") or "vertical")
            x = kwargs.get("x")
            y = kwargs.get("y")
            from_model = not bool(policy_ctx.get("coordinates_already_scaled", False))
            self.scroll(
                clicks=clicks,
                x=int(x) if x is not None else None,
                y=int(y) if y is not None else None,
                dx=dx,
                dy=dy,
                axis=axis,
                from_model_coords=from_model,
            )
            return {"success": True, "action": f"Scrolled (clicks={clicks}, dx={dx}, dy={dy}, axis={axis})"}

        elif name in ("type_text", "type", "write"):
            text = str(kwargs.get("text") or kwargs.get("query") or "")
            sensitive = _parse_bool(kwargs.get("sensitive"), default=False) or SafetyPolicy.is_sensitive_context(
                active_ctx, "type_text", {"text": text, **kwargs}
            )
            self.type_text(text, sensitive=sensitive, context=active_ctx) if (sensitive or active_ctx) else self.type_text(text)
            return {
                "success": True,
                "action": "type_text",
                "text": "[REDACTED]" if sensitive else text,
                "sensitive": sensitive,
                "summary": "Typed '[REDACTED]'" if sensitive else f"Typed '{text}'",
            }

        elif name in ("press_key", "key", "press"):
            key = str(kwargs.get("key") or "enter")
            self.press_key(key)
            return {
                "success": True,
                "action": "press_key",
                "key": key,
                "summary": f"Pressed key '{key}'"
            }

        elif name == "hotkey":
            raw_keys = kwargs.get("keys")
            if isinstance(raw_keys, str):
                keys = [k.strip() for k in re.split(r"[+\s,]+", raw_keys) if k.strip()]
            elif isinstance(raw_keys, (list, tuple)):
                keys = [str(k).strip() for k in raw_keys if str(k).strip()]
            else:
                keys = [str(k).strip() for k in (kwargs.get("key1"), kwargs.get("key2"), kwargs.get("key3")) if k]
            self.hotkey(*keys)
            return {"success": True, "action": f"Pressed hotkey {'+'.join(keys)}"}

        elif name in ("wait", "sleep", "pause", "delay"):
            sec = kwargs.get("seconds") or kwargs.get("sec") or kwargs.get("duration") or kwargs.get("time") or 2.0
            if isinstance(sec, str):
                try:
                    sec = float(sec)
                except ValueError:
                    sec = 2.0
            return self.wait(float(sec))

        elif name in ("take_screenshot", "screenshot", "capture_screen", "capture_desktop"):
            return self.take_screenshot()

        elif name in ("focus_window", "activate_window", "window_focus", "switch_window"):
            q = kwargs.get("query") or kwargs.get("name") or kwargs.get("title") or kwargs.get("app") or ""
            if not q and kwargs:
                q = list(kwargs.values())[0]
            return self.focus_window(str(q))

        elif name == "open_app":
            app = kwargs.get("app_name") or kwargs.get("app") or ""
            ok = self.open_app(app)
            return {"success": ok, "action": f"Opened app '{app}'"}

        elif name in ("open_folder", "open_directory"):
            folder = kwargs.get("folder_path") or kwargs.get("path") or kwargs.get("folder") or "."
            select_file = kwargs.get("select_file")
            ok = self.open_folder(str(folder), select_file=str(select_file) if select_file else None)
            return {"success": ok, "action": "open_folder", "folder_path": str(folder)}

        elif name == "open_file":
            file_p = kwargs.get("file_path") or kwargs.get("path") or ""
            app = kwargs.get("app") or "auto"
            ok = self.open_file(str(file_p), app=str(app))
            return {"success": ok, "action": "open_file", "file_path": str(file_p)}

        # --- 8. Extended Daily Workflows (Git, Packages, Backups, Images, Calls, Timers, Auth, Finance, Games) ---
        with self.daily._bypass_policy_check():
            daily_res = self._dispatch_daily_tool(name, kwargs)
        if daily_res is not None:
            return daily_res

        return {"success": False, "error": f"Unknown tool: '{tool_name}'"}

    def _dispatch_daily_tool(self, name: str, kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Dispatches extended daily workflow tools after dispatch_tool authorization."""
        if name == "git_status":
            from pathlib import Path
            raw_repo = kwargs.get("repo_path") or kwargs.get("path")
            if not raw_repo and kwargs.get("query"):
                q_path = Path(str(kwargs["query"])).expanduser()
                if q_path.is_dir():
                    raw_repo = str(q_path)
            return self.git_status(repo_path=str(raw_repo) if raw_repo else None)

        elif name == "git_commit":
            return self.git_commit(
                repo_path=str(kwargs.get("repo_path") or kwargs.get("path") or "."),
                message=str(kwargs.get("message") or ""),
                files=kwargs.get("files"),
            )

        elif name == "git_push":
            return self.git_push(
                repo_path=str(kwargs.get("repo_path") or kwargs.get("path") or "."),
                remote=str(kwargs.get("remote") or "origin"),
                branch=kwargs.get("branch"),
            )

        elif name in ("search_package", "lookup_package", "find_package"):
            return self.search_package(
                query=str(kwargs.get("query") or kwargs.get("package") or ""),
                ecosystem=str(kwargs.get("ecosystem") or "python"),
            )

        elif name == "download_package":
            return self.download_package(
                package=str(kwargs.get("package") or kwargs.get("query") or ""),
                dest_dir=str(kwargs.get("dest_dir") or "~/Downloads"),
                ecosystem=str(kwargs.get("ecosystem") or "python"),
            )

        elif name == "install_package":
            return self.install_package(
                package=str(kwargs.get("package") or kwargs.get("query") or ""),
                ecosystem=str(kwargs.get("ecosystem") or "pip"),
            )

        elif name == "backup_files":
            return self.backup_files(
                source_dir=str(kwargs.get("source_dir") or kwargs.get("src_dir") or ""),
                dest_archive=str(kwargs.get("dest_archive") or kwargs.get("dest_path") or ""),
                overwrite=_parse_bool(kwargs.get("overwrite"), default=False),
            )

        elif name in ("run_system_update", "system_update"):
            return self.run_system_update(
                manager=str(kwargs.get("manager") or "apt"),
                dry_run=_parse_bool(kwargs.get("dry_run"), default=False),
            )

        elif name == "edit_image":
            return self.edit_image(
                source_path=str(kwargs.get("source_path") or kwargs.get("path") or ""),
                output_path=str(kwargs.get("output_path") or kwargs.get("dest_path") or ""),
                operation=str(kwargs.get("operation") or "resize"),
                width=kwargs.get("width"),
                height=kwargs.get("height"),
                box=kwargs.get("box"),
                text=kwargs.get("text"),
            )

        elif name == "join_video_call":
            return self.join_video_call(
                platform=str(kwargs.get("platform") or "meet"),
                meeting_id_or_url=str(kwargs.get("meeting_id_or_url") or kwargs.get("url") or kwargs.get("meeting_id") or ""),
            )

        elif name == "send_chat_message":
            return self.send_chat_message(
                platform=str(kwargs.get("platform") or "slack"),
                channel_or_contact=str(kwargs.get("channel_or_contact") or kwargs.get("channel") or kwargs.get("contact") or ""),
                message=str(kwargs.get("message") or kwargs.get("text") or ""),
                draft_only=_parse_bool(kwargs.get("draft_only"), default=False),
            )

        elif name == "set_timer":
            mins = kwargs.get("minutes") if kwargs.get("minutes") is not None else kwargs.get("duration")
            return self.set_timer(
                minutes=mins if mins is not None else 0,
                label=str(kwargs.get("label") or "Timer"),
            )

        elif name == "lookup_password_entry":
            return self.lookup_password_entry(
                service=str(kwargs.get("service") or kwargs.get("query") or ""),
                store_path=kwargs.get("store_path"),
            )

        elif name == "login_account":
            return self.login_account(
                service=str(kwargs.get("service") or ""),
                username=str(kwargs.get("username") or ""),
                password=kwargs.get("password"),
                url=kwargs.get("url"),
            )

        elif name == "compare_prices":
            return self.compare_prices(
                query=str(kwargs.get("query") or kwargs.get("item") or ""),
                sources=kwargs.get("sources"),
                max_results=int(kwargs.get("max_results", 5)),
            )

        elif name == "checkout_order":
            return self.checkout_order(
                merchant=str(kwargs.get("merchant") or ""),
                item=str(kwargs.get("item") or ""),
                total_amount=kwargs.get("total_amount"),
                payment_method=kwargs.get("payment_method"),
            )

        elif name == "check_bank_balance":
            return self.check_bank_balance(
                account=str(kwargs.get("account") or "checking"),
                store_path=kwargs.get("store_path"),
            )

        elif name == "pay_bill":
            return self.pay_bill(
                payee=str(kwargs.get("payee") or kwargs.get("biller") or ""),
                amount=kwargs.get("amount", 0),
                account=str(kwargs.get("account") or "checking"),
                due_date=kwargs.get("due_date"),
                store_path=kwargs.get("store_path"),
            )

        elif name == "launch_game":
            return self.launch_game(
                game_name_or_path=str(kwargs.get("game_name_or_path") or kwargs.get("game") or kwargs.get("path") or ""),
                args=kwargs.get("args"),
            )

        return None

    def screenshot(self, return_format: str = "base64") -> Tuple[Any, Dict[str, int]]:
        """
        Captures a model-optimized downscaled screenshot.
        :param return_format: 'base64', 'pil', or 'bytes'
        """
        return self.display.capture(return_format=return_format)

    def move(self, x: int, y: int, smooth: bool = True) -> Tuple[int, int]:
        """Moves cursor to (x, y) in downscaled `display.model_resolution` coordinates.

        For model-emitted `0–1000` normalized coordinates, System 0 maps them to
        screen pixels via `scale_coordinate_args()` in `friday_harness/runtime/policy.py`.
        """
        return self.mouse.move(x=x, y=y, smooth=smooth, from_model_coords=True)

    def click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        button: str = "left",
        clicks: int = 1,
        from_model_coords: bool = True,
        action: str = "click",
        modifier: str = "none",
    ) -> Dict[str, Any]:
        """Clicks or presses/releases a mouse button at (x, y) with optional modifier."""
        phys_coords = None
        if x is not None and y is not None:
            if from_model_coords and self.display:
                phys_coords = self.display.model_to_physical(x, y)
            else:
                phys_coords = (x, y)
        self.mouse.click(
            x=x,
            y=y,
            button=button,
            clicks=clicks,
            from_model_coords=from_model_coords,
            action=action,
            modifier=modifier,
        )
        return {
            "success": True,
            "action": "click",
            "model_coords": (x, y),
            "physical_coords": phys_coords,
            "button": button,
            "clicks": clicks,
            "mouse_action": action,
            "modifier": modifier,
        }

    def double_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        from_model_coords: bool = True,
    ) -> Dict[str, Any]:
        """Double clicks at (x, y) in downscaled `display.model_resolution` coordinates.

        Model-emitted `0–1000` normalized coordinates are scaled upstream by System 0
        (`scale_coordinate_args()` in `friday_harness/runtime/policy.py`).
        """
        phys_coords = None
        if x is not None and y is not None:
            if from_model_coords and self.display:
                phys_coords = self.display.model_to_physical(x, y)
            else:
                phys_coords = (x, y)
        self.mouse.double_click(x=x, y=y, from_model_coords=from_model_coords)
        return {
            "success": True,
            "action": "double_click",
            "model_coords": (x, y),
            "physical_coords": phys_coords
        }

    def right_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        from_model_coords: bool = True,
    ) -> Dict[str, Any]:
        """Right clicks at (x, y) in downscaled `display.model_resolution` coordinates.

        Model-emitted `0–1000` normalized coordinates are scaled upstream by System 0
        (`scale_coordinate_args()` in `friday_harness/runtime/policy.py`).
        """
        phys_coords = None
        if x is not None and y is not None:
            if from_model_coords and self.display:
                phys_coords = self.display.model_to_physical(x, y)
            else:
                phys_coords = (x, y)
        self.mouse.right_click(x=x, y=y, from_model_coords=from_model_coords)
        return {
            "success": True,
            "action": "right_click",
            "model_coords": (x, y),
            "physical_coords": phys_coords
        }

    def set_cursor_callback(self, callback: Optional[Any]) -> None:
        """Registers a live cursor movement callback `(phys_x, phys_y, state)` on `self.mouse`."""
        if hasattr(self.mouse, "set_cursor_callback"):
            self.mouse.set_cursor_callback(callback)

    def get_active_element(self, element_id: Any) -> Optional[Any]:
        """Returns the grounded UIElement for `element_id`, or None if unavailable."""
        _, elem, err = self._resolve_element(element_id)
        return None if err is not None else elem

    def set_active_elements(self, element_map: Dict[int, Any]) -> None:
        """Stores the current step's grounded UIElement map (id -> UIElement) for ID-based actions."""
        self._active_elements = {int(k): v for k, v in (element_map or {}).items()}

    def _resolve_element(self, element_id: Any) -> Tuple[Optional[int], Optional[Any], Optional[Dict[str, Any]]]:
        try:
            eid = int(element_id)
        except (TypeError, ValueError):
            return None, None, {
                "success": False,
                "error": f"Element id {element_id} not found in current screen elements.",
            }
        elem = self._active_elements.get(eid)
        if elem is None:
            return None, None, {
                "success": False,
                "error": f"Element id {element_id} not found in current screen elements.",
            }
        return eid, elem, None

    def _element_click_coords(self, element: Any) -> Tuple[int, int]:
        scaling_on = getattr(self, "enable_scaling", getattr(self.display, "enable_scaling", True))
        if not scaling_on:
            if hasattr(element, "center_physical"):
                cx, cy = element.center_physical
                return int(cx), int(cy)
            if hasattr(element, "bbox_physical") and element.bbox_physical:
                x1, y1, x2, y2 = element.bbox_physical
                return int((x1 + x2) // 2), int((y1 + y2) // 2)
        if hasattr(element, "center_model"):
            cx, cy = element.center_model
            return int(cx), int(cy)
        x1, y1, x2, y2 = element.bbox_model
        return int((x1 + x2) // 2), int((y1 + y2) // 2)

    def click_element(self, element_id: int) -> Dict[str, Any]:
        """Clicks the center of a grounded UIElement identified by its SoM element_id."""
        eid, elem, err = self._resolve_element(element_id)
        if err is not None:
            return err
        cx, cy = self._element_click_coords(elem)
        self.click(cx, cy)
        return {
            "success": True,
            "action": "click_element",
            "element_id": eid,
            "element_name": getattr(elem, "name", ""),
            "bbox_physical": list(getattr(elem, "bbox_physical", ())),
            "bbox_model": list(getattr(elem, "bbox_model", ())),
        }

    def double_click_element(self, element_id: int) -> Dict[str, Any]:
        """Double-clicks the center of a grounded UIElement identified by its SoM element_id."""
        eid, elem, err = self._resolve_element(element_id)
        if err is not None:
            return err
        cx, cy = self._element_click_coords(elem)
        self.double_click(cx, cy)
        return {
            "success": True,
            "action": "double_click_element",
            "element_id": eid,
            "element_name": getattr(elem, "name", ""),
            "bbox_physical": list(getattr(elem, "bbox_physical", ())),
            "bbox_model": list(getattr(elem, "bbox_model", ())),
        }

    def type_into_element(self, element_id: int, text: str, enter: bool = False) -> Dict[str, Any]:
        """Clicks a grounded UIElement to focus it, types text, and optionally presses Enter."""
        eid, elem, err = self._resolve_element(element_id)
        if err is not None:
            return err
        cx, cy = self._element_click_coords(elem)
        self.click(cx, cy)
        self.type_text(str(text))
        if enter:
            self.press_key("enter")
        return {
            "success": True,
            "action": "type_into_element",
            "element_id": eid,
            "element_name": getattr(elem, "name", ""),
            "text": str(text),
            "enter": bool(enter),
            "bbox_physical": list(getattr(elem, "bbox_physical", ())),
            "bbox_model": list(getattr(elem, "bbox_model", ())),
        }

    def drag(
        self,
        to_x: int,
        to_y: int,
        button: str = "left",
        from_model_coords: bool = True,
        from_x: Optional[int] = None,
        from_y: Optional[int] = None,
        modifier: str = "none",
    ) -> Dict[str, Any]:
        """Drags mouse from (from_x, from_y) to (to_x, to_y)."""
        phys_coords = (
            self.display.model_to_physical(to_x, to_y)
            if (from_model_coords and self.display)
            else (to_x, to_y)
        )
        self.mouse.drag(
            to_x=to_x,
            to_y=to_y,
            button=button,
            from_model_coords=from_model_coords,
            from_x=from_x,
            from_y=from_y,
            modifier=modifier,
        )
        return {
            "success": True,
            "action": "drag",
            "from_coords": (from_x, from_y),
            "model_coords": (to_x, to_y),
            "physical_coords": phys_coords,
            "modifier": modifier,
        }

    def scroll(
        self,
        clicks: int = 0,
        *,
        x: Optional[int] = None,
        y: Optional[int] = None,
        dx: int = 0,
        dy: int = 0,
        axis: str = "vertical",
        from_model_coords: bool = True,
    ) -> Dict[str, Any]:
        """Scrolls vertically or horizontally at an optional target."""
        self.mouse.scroll(
            clicks=clicks,
            x=x,
            y=y,
            dx=dx,
            dy=dy,
            axis=axis,
            from_model_coords=from_model_coords,
        )
        return {"success": True, "action": "scroll", "clicks": clicks, "dx": dx, "dy": dy, "axis": axis}

    def key_hold(self, key: str, duration_ms: int = 300) -> Dict[str, Any]:
        """Holds a keyboard key down for `duration_ms` milliseconds."""
        self.keyboard.key_hold(key, duration_ms=duration_ms)
        return {"success": True, "action": "key_hold", "key": key, "duration_ms": int(duration_ms)}

    def type_text(
        self,
        text: str,
        sensitive: bool = False,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Types text quickly via clipboard injection (or keystrokes when sensitive=True)."""
        is_sens = bool(sensitive) or SafetyPolicy.is_sensitive_context(
            context, "type_text", {"text": text, "sensitive": sensitive}
        )
        if is_sens:
            self.keyboard.write(text, fast_mode=False, sensitive=True, context=context)
        else:
            self.keyboard.write(text, fast_mode=True, context=context)
        return {
            "success": True,
            "action": "type_text",
            "text": "[REDACTED]" if is_sens else text,
            "sensitive": is_sens,
        }

    def press_key(self, key: str) -> Dict[str, Any]:
        """Presses a single key (e.g. 'enter', 'esc') or a '+'-joined combo (e.g. 'ctrl+s')."""
        raw = str(key or "").strip()
        if "+" in raw and len(raw) > 1:
            parts = [p.strip() for p in raw.split("+") if p.strip()]
            if len(parts) > 1:
                self.keyboard.hotkey(*parts)
                return {"success": True, "action": "press_key", "key": raw, "keys": parts}
        self.keyboard.press(raw)
        return {"success": True, "action": "press_key", "key": raw}

    def hotkey(self, *keys: str) -> Dict[str, Any]:
        """Triggers a shortcut (e.g. 'ctrl', 'c' or 'command', 'space')."""
        self.keyboard.hotkey(*keys)
        return {"success": True, "action": "hotkey", "keys": list(keys)}

    def open_app(self, app_name: str) -> bool:
        """Launches an app or opens a URL."""
        return self.os.open_app(app_name)

    def open_folder(self, folder_path: str, select_file: Optional[str] = None) -> bool:
        """Opens a directory in the desktop file manager (Dolphin / Nautilus / Explorer)."""
        return self.os.open_folder(folder_path, select_file=select_file)

    def open_file(self, file_path: str, app: str = "auto") -> bool:
        """Opens a file in the appropriate desktop application (LibreOffice, Kate, Firefox, etc.)."""
        return self.os.open_file(file_path, app=app)

    def get_info(self) -> Dict[str, Any]:
        """Returns harness capabilities and screen resolutions."""
        pw, ph = self.display.physical_resolution
        sw, sh = self.display.model_resolution
        return {
            "platform": self.os.system,
            "physical_resolution": f"{pw}x{ph}",
            "model_resolution": f"{sw}x{sh}",
            "scaling_enabled": self.display.enable_scaling,
        }

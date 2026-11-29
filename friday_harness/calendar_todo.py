"""
Friday Harness - Calendar, Schedule, Reminders & To-Do List Module
==================================================================
Provides daily personal organization capabilities:
- Checking daily schedules and upcoming meetings
- Adding new meetings (with RFC-5545 .ics export)
- Setting reminders (with desktop notifications)
- Managing and ticking off completed tasks in to-do lists
"""

import html as html_lib
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

from .os_control import OsController


DEFAULT_SEED_MEETINGS: List[Dict[str, Any]] = [
    {
        "id": "evt_001",
        "title": "Daily Engineering Standup",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "start_time": "09:30",
        "end_time": "09:45",
        "attendees": ["team@company.com"],
        "location": "Microsoft Teams / Room B",
        "description": "Quick daily sync on sprint blockers and progress."
    },
    {
        "id": "evt_002",
        "title": "Product Design & UI Review",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "start_time": "14:00",
        "end_time": "15:00",
        "attendees": ["sarah.connor@company.com", "design@company.com"],
        "location": "Conference Room 3",
        "description": "Review desktop assistant workflows and user experience."
    }
]


DEFAULT_SEED_TODOS: List[Dict[str, Any]] = [
    {
        "id": "todo_1",
        "task": "Review Q4 architecture slides",
        "priority": "high",
        "due_date": datetime.now().strftime("%Y-%m-%d"),
        "completed": False,
        "completed_at": None
    },
    {
        "id": "todo_2",
        "task": "Organize Downloads folder and archive old reports",
        "priority": "normal",
        "due_date": datetime.now().strftime("%Y-%m-%d"),
        "completed": False,
        "completed_at": None
    },
    {
        "id": "todo_3",
        "task": "Draft weekly status update email",
        "priority": "normal",
        "due_date": datetime.now().strftime("%Y-%m-%d"),
        "completed": False,
        "completed_at": None
    }
]


class CalendarTodoController:
    """
    Manages user calendar events, daily schedule checks, reminders, and to-do lists.
    """

    def __init__(self, storage_dir: Optional[str] = None, os_controller: Optional[Any] = None):
        if storage_dir:
            base = Path(storage_dir).expanduser().resolve()
        else:
            base = Path.home() / ".friday" / "planner"
            try:
                base.mkdir(parents=True, exist_ok=True)
            except OSError:
                base = Path(tempfile.gettempdir()) / "friday_harness" / "planner"
        self.storage_dir = base
        self.ics_dir = self.storage_dir / "ics"
        self.planner_file = self.storage_dir / "planner.json"
        self.dashboard_file = self.storage_dir / "calendar_dashboard.html"
        self.os = os_controller
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        try:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            self.ics_dir.mkdir(parents=True, exist_ok=True)
            if not self.planner_file.exists():
                initial = {
                    "meetings": [dict(m) for m in DEFAULT_SEED_MEETINGS],
                    "todos": [dict(t) for t in DEFAULT_SEED_TODOS],
                    "reminders": []
                }
                self._save_state(initial)
        except Exception:
            pass

    def _load_state(self) -> Dict[str, Any]:
        self._ensure_initialized()
        try:
            data = json.loads(self.planner_file.read_text(encoding="utf-8"))
            data.setdefault("meetings", [dict(m) for m in DEFAULT_SEED_MEETINGS])
            data.setdefault("todos", [dict(t) for t in DEFAULT_SEED_TODOS])
            data.setdefault("reminders", [])
            return data
        except Exception:
            return {
                "meetings": [dict(m) for m in DEFAULT_SEED_MEETINGS],
                "todos": [dict(t) for t in DEFAULT_SEED_TODOS],
                "reminders": []
            }

    def _save_state(self, state: Dict[str, Any]) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.planner_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        self._sync_dashboard(state)

    def _sync_dashboard(self, state: Dict[str, Any]) -> None:
        """Generates a visual HTML Calendar & To-Do Dashboard file."""
        try:
            meetings = state.get("meetings", [])
            todos = state.get("todos", [])
            reminders = state.get("reminders", [])

            m_rows = []
            for m in meetings:
                m_rows.append(
                    f"<tr><td>{html_lib.escape(str(m.get('date', '')))}</td>"
                    f"<td><b>{html_lib.escape(str(m.get('start_time', '')))} - {html_lib.escape(str(m.get('end_time', '')))}</b></td>"
                    f"<td>{html_lib.escape(str(m.get('title', '')))}</td>"
                    f"<td>{html_lib.escape(str(m.get('location', '')))}</td></tr>"
                )
            t_rows = []
            for t in todos:
                chk = "&#9745; Completed" if t.get("completed") else "&#9744; Pending"
                style = "text-decoration:line-through;color:#64748b;" if t.get("completed") else "font-weight:600;"
                t_rows.append(
                    f"<tr><td>{html_lib.escape(str(t.get('id', '')))}</td>"
                    f"<td style='{style}'>{html_lib.escape(str(t.get('task', '')))}</td>"
                    f"<td>{html_lib.escape(str(t.get('priority', 'normal')))}</td>"
                    f"<td>{chk}</td></tr>"
                )
            r_rows = []
            for r in reminders:
                r_rows.append(
                    f"<li><b>{html_lib.escape(str(r.get('title', '')))}</b> — "
                    f"{html_lib.escape(str(r.get('remind_at', '')))} ({html_lib.escape(str(r.get('priority', 'normal')))})</li>"
                )

            html = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<title>Friday Calendar & To-Do Planner</title>"
                "<style>body{font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:24px;}"
                "h1,h2{color:#38bdf8;}table{width:100%;border-collapse:collapse;margin-bottom:24px;background:#1e293b;border-radius:8px;overflow:hidden;}"
                "th,td{padding:10px 14px;border-bottom:1px solid #334155;text-align:left;}th{background:#0284c7;color:#fff;}</style>"
                "</head><body>"
                "<h1>Friday Daily Schedule &amp; To-Do List</h1>"
                "<h2>Upcoming Meetings</h2>"
                f"<table><tr><th>Date</th><th>Time</th><th>Title</th><th>Location</th></tr>{''.join(m_rows)}</table>"
                "<h2>To-Do List</h2>"
                f"<table><tr><th>ID</th><th>Task</th><th>Priority</th><th>Status</th></tr>{''.join(t_rows)}</table>"
                "<h2>Active Reminders</h2>"
                f"<ul>{''.join(r_rows) or '<li>No active reminders</li>'}</ul>"
                "</body></html>"
            )
            self.dashboard_file.write_text(html, encoding="utf-8")
        except Exception:
            pass

    def check_schedule(
        self,
        date: Optional[str] = None,
        include_todos: bool = True,
        open_view: bool = True
    ) -> Dict[str, Any]:
        """
        Reviews the daily calendar schedule, active reminders, and pending to-do tasks.
        Opens the Calendar & To-Do dashboard and planner folder.
        """
        state = self._load_state()
        self._sync_dashboard(state)
        target_date = (date or "").strip()
        if target_date.lower() in ("today", "hoy", ""):
            target_date = datetime.now().strftime("%Y-%m-%d")

        all_meetings = state.get("meetings", [])
        day_meetings = [m for m in all_meetings if not date or m.get("date") == target_date]
        if not day_meetings and not date:
            day_meetings = all_meetings

        day_meetings.sort(key=lambda x: (x.get("date", ""), x.get("start_time", "")))

        todos = state.get("todos", [])
        pending_todos = [t for t in todos if not t.get("completed", False)]
        completed_todos = [t for t in todos if t.get("completed", False)]
        reminders = state.get("reminders", [])

        lines = [f"Schedule for {target_date}:"]
        if day_meetings:
            for m in day_meetings:
                lines.append(
                    f"- [{m.get('start_time', '09:00')} - {m.get('end_time', '10:00')}] "
                    f"{m.get('title')} ({m.get('location', 'No location')})"
                )
        else:
            lines.append("- No meetings scheduled.")

        if include_todos:
            lines.append(f"\nTo-Do List ({len(pending_todos)} pending, {len(completed_todos)} completed):")
            for t in pending_todos:
                lines.append(f"- [ ] ({t['id']}) {t['task']} [Priority: {t.get('priority', 'normal')}]")
            for t in completed_todos:
                lines.append(f"- [x] ({t['id']}) {t['task']}")

        if reminders:
            lines.append(f"\nReminders ({len(reminders)}):")
            for r in reminders[-5:]:
                lines.append(f"- {r.get('title')} (at {r.get('remind_at', 'soon')})")

        app_opened = False
        if open_view and self.os and not OsController.is_headless():
            try:
                if hasattr(self.os, "open_file"):
                    app_opened = self.os.open_file(str(self.dashboard_file), auto_focus=True)
                if hasattr(self.os, "open_folder"):
                    self.os.open_folder(str(self.storage_dir), auto_focus=False)
            except Exception:
                pass

        return {
            "success": True,
            "action": "check_schedule",
            "date": target_date,
            "meetings": day_meetings,
            "meeting_count": len(day_meetings),
            "pending_todos": pending_todos,
            "completed_todos": completed_todos,
            "reminders": reminders,
            "dashboard_path": str(self.dashboard_file),
            "app_opened": app_opened,
            "summary": "\n".join(lines)
        }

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
        """
        Adds a new meeting to the user's calendar and generates an RFC-5545 .ics event file.
        """
        clean_title = (title or "Team Meeting").strip()
        clean_date = (date or "").strip()
        if not clean_date or clean_date.lower() in ("today", "hoy"):
            clean_date = datetime.now().strftime("%Y-%m-%d")

        clean_start = (start_time or "10:00").strip()
        clean_end = (end_time or "11:00").strip()

        att_list: List[str] = []
        if isinstance(attendees, list):
            att_list = [str(a).strip() for a in attendees if str(a).strip()]
        elif isinstance(attendees, str) and attendees.strip():
            att_list = [a.strip() for a in attendees.split(",") if a.strip()]

        state = self._load_state()
        meetings = state.setdefault("meetings", [])
        evt_id = f"evt_{int(time.time())}_{len(meetings) + 1}"

        slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", clean_title.lower()).strip("_") or "meeting"
        self.ics_dir.mkdir(parents=True, exist_ok=True)
        ics_path = self.ics_dir / f"{evt_id}_{slug}.ics"

        dt_compact = clean_date.replace("-", "")
        st_compact = clean_start.replace(":", "")[:4].ljust(4, "0") + "00"
        et_compact = clean_end.replace(":", "")[:4].ljust(4, "0") + "00"

        def _ics_escape(val: str) -> str:
            return re.sub(r"[\r\n]+", " ", str(val or "")).replace(",", "\\,").replace(";", "\\;")

        ics_content = (
            "BEGIN:VCALENDAR\n"
            "VERSION:2.0\n"
            "PRODID:-//OpenFriday//Calendar Harness//EN\n"
            "BEGIN:VEVENT\n"
            f"UID:{evt_id}@friday.local\n"
            f"SUMMARY:{_ics_escape(clean_title)}\n"
            f"DTSTART:{dt_compact}T{st_compact}\n"
            f"DTEND:{dt_compact}T{et_compact}\n"
            f"LOCATION:{_ics_escape(location)}\n"
            f"DESCRIPTION:{_ics_escape(description)}\n"
            "END:VEVENT\n"
            "END:VCALENDAR\n"
        )
        ics_path.write_text(ics_content, encoding="utf-8")

        event_record = {
            "id": evt_id,
            "title": clean_title,
            "date": clean_date,
            "start_time": clean_start,
            "end_time": clean_end,
            "attendees": att_list,
            "location": location,
            "description": description,
            "ics_path": str(ics_path)
        }
        meetings.append(event_record)
        self._save_state(state)

        app_opened = False
        if self.os and not OsController.is_headless():
            try:
                if hasattr(self.os, "open_folder"):
                    app_opened = self.os.open_folder(str(self.ics_dir), select_file=str(ics_path), auto_focus=True)
                if hasattr(self.os, "open_file"):
                    self.os.open_file(str(self.dashboard_file), auto_focus=False)
            except Exception:
                pass

        return {
            "success": True,
            "action": "add_meeting",
            "meeting": event_record,
            "meeting_id": evt_id,
            "title": clean_title,
            "date": clean_date,
            "start_time": clean_start,
            "end_time": clean_end,
            "ics_path": str(ics_path),
            "app_opened": app_opened,
            "message": f"Added meeting '{clean_title}' on {clean_date} ({clean_start}-{clean_end}) and exported {ics_path}."
        }

    def set_reminder(
        self,
        title: str,
        remind_at: str = "",
        priority: str = "normal",
        notify_desktop: bool = True
    ) -> Dict[str, Any]:
        """
        Creates a reminder and optionally triggers a desktop notification.
        """
        clean_title = (title or "").strip()
        if not clean_title:
            return {"success": False, "action": "set_reminder", "error": "Reminder title cannot be empty."}

        clean_when = (remind_at or "Today").strip()
        state = self._load_state()
        reminders = state.setdefault("reminders", [])
        rem_id = f"rem_{int(time.time())}_{len(reminders) + 1}"

        record = {
            "id": rem_id,
            "title": clean_title,
            "remind_at": clean_when,
            "priority": priority,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "active": True
        }
        reminders.append(record)
        self._save_state(state)

        if notify_desktop and self.os and not OsController.is_headless():
            try:
                self.os.notify(f"Reminder ({clean_when})", clean_title)
            except Exception:
                pass

        return {
            "success": True,
            "action": "set_reminder",
            "reminder_id": rem_id,
            "title": clean_title,
            "remind_at": clean_when,
            "priority": priority,
            "message": f"Set reminder '{clean_title}' for {clean_when}."
        }

    def list_todos(self, status: str = "all") -> Dict[str, Any]:
        """Lists tasks from the to-do list ('all', 'pending', or 'completed')."""
        state = self._load_state()
        todos = state.get("todos", [])
        st = (status or "all").strip().lower()
        if st == "pending":
            filtered = [t for t in todos if not t.get("completed", False)]
        elif st == "completed":
            filtered = [t for t in todos if t.get("completed", False)]
        else:
            filtered = todos

        lines = [
            f"{'[x]' if t.get('completed') else '[ ]'} ({t['id']}) {t['task']}"
            for t in filtered
        ]
        return {
            "success": True,
            "action": "list_todos",
            "status_filter": st,
            "count": len(filtered),
            "todos": filtered,
            "summary": "\n".join(lines) if lines else "No to-do items found."
        }

    def add_todo(
        self,
        task: str,
        priority: str = "normal",
        due_date: str = ""
    ) -> Dict[str, Any]:
        """Adds a new task to the to-do list."""
        clean_task = (task or "").strip()
        if not clean_task:
            return {"success": False, "action": "add_todo", "error": "Task description cannot be empty."}

        state = self._load_state()
        todos = state.setdefault("todos", [])
        todo_id = f"todo_{len(todos) + 1}"

        item = {
            "id": todo_id,
            "task": clean_task,
            "priority": priority or "normal",
            "due_date": due_date or datetime.now().strftime("%Y-%m-%d"),
            "completed": False,
            "completed_at": None
        }
        todos.append(item)
        self._save_state(state)

        return {
            "success": True,
            "action": "add_todo",
            "todo_id": todo_id,
            "task": clean_task,
            "todo": item,
            "message": f"Added task '{clean_task}' ({todo_id}) to your to-do list."
        }

    def complete_todo(self, task_id_or_query: Union[str, int]) -> Dict[str, Any]:
        """
        Ticks off a task as completed by ID (e.g. 'todo_1'), 1-based index, or substring match.
        """
        query_str = str(task_id_or_query or "").strip()
        if not query_str:
            return {"success": False, "action": "complete_todo", "error": "Task ID or name is required."}

        state = self._load_state()
        todos = state.get("todos", [])
        q_low = query_str.lower()

        matched_todo: Optional[Dict[str, Any]] = None
        for idx, t in enumerate(todos, 1):
            if t.get("id", "").lower() == q_low or str(idx) == q_low:
                matched_todo = t
                break
            if q_low in t.get("task", "").lower():
                matched_todo = t
                break

        if matched_todo is None:
            return {
                "success": False,
                "action": "complete_todo",
                "error": f"No task found matching '{query_str}'."
            }

        matched_todo["completed"] = True
        matched_todo["completed_at"] = datetime.now().isoformat(timespec="seconds")
        self._save_state(state)

        if self.os and not OsController.is_headless():
            try:
                if hasattr(self.os, "open_file"):
                    self.os.open_file(str(self.dashboard_file), auto_focus=True)
            except Exception:
                pass

        return {
            "success": True,
            "action": "complete_todo",
            "todo_id": matched_todo["id"],
            "task": matched_todo["task"],
            "completed": True,
            "todo": matched_todo,
            "dashboard_path": str(self.dashboard_file),
            "message": f"Completed task '{matched_todo['task']}' ({matched_todo['id']})."
        }

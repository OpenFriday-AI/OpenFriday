"""
Friday Harness - Deterministic MEA Auditor
==========================================
Adapted from AMAP-ML/LongHorizon-Harness (Manage-Execute-Audit architecture).
Independently verifies environment ground truth (file system, process tree,
search outputs, command exit codes, email draft safety, calendar/todos, media)
without trusting model self-reports.
"""

import csv
import os
import re
import subprocess
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

from .safety import SafetyPolicy, redact_secrets
from .ledger import WorkspaceSnapshot

logger = logging.getLogger("FridayAuditor")


@dataclass
class AuditReport:
    """Outcome of independent verification."""
    passed: bool
    reason: str
    verified_facts: Dict[str, Any] = field(default_factory=dict)
    suggested_recovery: Optional[str] = None


class DeterministicAuditor:
    """
    Read-only independent verification engine.
    Ensures state updates and subtask completion are backed by real OS state.
    """

    def __init__(self, default_work_dir: Optional[str] = None):
        self.default_work_dir = Path(default_work_dir or Path.home() / "Desktop").expanduser().resolve()

    def audit_action(
        self,
        tool_name: str,
        params: Dict[str, Any],
        tool_output: Any,
        context: Optional[Dict[str, Any]] = None,
    ) -> AuditReport:
        """
        Audits the execution of a tool against physical OS / environment state.
        """
        raw_name = tool_name.strip()
        if raw_name.startswith("computer."):
            raw_name = raw_name[len("computer."):]
        name = raw_name.lower().replace("-", "_")

        # Early check for policy denials across any non-specialized tool
        if isinstance(tool_output, dict) and (tool_output.get("blocked_by_policy") or tool_output.get("requires_confirmation")) and name not in ("send_email", "email.send", "email_send", "mail_send", "deliver_email", "dispatch_email", "bash", "run_command", "terminal"):
            facts: Dict[str, Any] = {}
            if tool_output.get("blocked_by_policy"):
                facts["policy_blocked"] = True
            if tool_output.get("requires_confirmation"):
                facts["needs_human_confirmation"] = True
            return AuditReport(
                passed=False,
                reason=str(redact_secrets(tool_output.get("error") or "Action blocked by safety policy.")),
                verified_facts=facts,
            )

        # =====================================================================
        # 1. Email Auditing (Strictly blocking send, verifying drafts/sort/spam)
        # =====================================================================
        if name in ("send_email", "email.send", "email_send", "mail_send", "deliver_email", "dispatch_email"):
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("sent") is True:
                sent_path = str(tool_output.get("sent_path") or "")
                if sent_path and not Path(sent_path).is_file():
                    return AuditReport(
                        passed=False,
                        reason=f"Sent email record missing on disk: {sent_path}",
                        verified_facts={"sent": False},
                    )
                return AuditReport(
                    passed=True,
                    reason=f"Verified human-approved email sent to '{tool_output.get('to', '')}'.",
                    verified_facts={"email_sent": True, "sent": True, "sent_path": sent_path},
                )
            return AuditReport(
                passed=False,
                reason="SAFETY POLICY BLOCKED: Sending emails is strictly prohibited. Only drafting is allowed.",
                verified_facts={"email_send_blocked": True, "sent": False},
                suggested_recovery="Use draft_email to save the message as a draft for the user to review."
            )

        elif name in ("draft_email", "email.draft", "compose_email", "write_email", "create_email_draft"):
            return self.audit_email_draft(params, tool_output)

        elif name in ("check_email", "email.check", "list_emails", "get_emails", "check_inbox", "check_mail") or (
            name == "email"
            and not any(params.get(k) for k in ("to", "subject", "body"))
            and any(k in params for k in ("folder", "filter", "query", "unread_only", "limit"))
        ):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                folder = tool_output.get("folder", "Inbox")
                total = tool_output.get("total_count", 0)
                unread = tool_output.get("unread_count", 0)
                return AuditReport(
                    passed=True,
                    reason=f"Checked email folder '{folder}': {total} message(s), {unread} unread.",
                    verified_facts={"email_checked": True, "email_folder": folder, "unread_count": unread, "email_count": total}
                )
            return AuditReport(passed=False, reason="Failed to check email folder.")

        elif name in ("read_email", "email.read", "open_email_message", "view_email"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                subj = tool_output.get("subject", "")
                msg_id = tool_output.get("id", "")
                return AuditReport(
                    passed=True,
                    reason=f"Read email '{subj}' ({msg_id}).",
                    verified_facts={"email_read": True, "email_id": msg_id, "email_subject": subj}
                )
            return AuditReport(passed=False, reason="Could not find or read the requested email.")

        elif name in ("sort_email", "email.sort", "move_email", "organize_email", "sort_mail"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                folder = tool_output.get("target_folder", "Archive")
                cnt = int(tool_output.get("moved_count", 0) or 0)
                return AuditReport(
                    passed=True,
                    reason=f"Sorted {cnt} email(s) into folder '{folder}'.",
                    verified_facts={
                        "email_sorted": True,
                        "target_folder": folder,
                        "sorted_count": cnt,
                        "moved_count": cnt,
                        "no_items_needed_moving": bool(tool_output.get("no_items_needed_moving", False)),
                    }
                )
            return AuditReport(passed=False, reason="Failed to sort emails.")

        elif name in ("delete_spam", "email.delete_spam", "clean_spam", "clear_spam", "purge_spam"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                cnt = tool_output.get("deleted_count", 0)
                return AuditReport(
                    passed=True,
                    reason=f"Deleted {cnt} spam email(s) (moved to Trash).",
                    verified_facts={"spam_deleted": True, "deleted_spam_count": cnt}
                )
            return AuditReport(passed=False, reason="Failed to clean spam messages.")

        # =====================================================================
        # 2. Web Browsing & Searching Auditing
        # =====================================================================
        elif name in ("browser.search", "browser_search", "search", "web_search"):
            return self.audit_web_search(params, tool_output)

        elif name in ("lookup_tutorial", "search_tutorials", "search_tutorial", "find_tutorial", "browser.lookup_tutorial"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                topic = tool_output.get("topic") or params.get("topic", "")
                if self._is_placeholder_query(topic):
                    return AuditReport(
                        passed=False,
                        reason=f"Placeholder tutorial topic '{topic}' rejected.",
                        suggested_recovery="Pass the real tutorial topic from the user's request.",
                    )
                cnt = tool_output.get("count", 0)
                return AuditReport(
                    passed=True,
                    reason=f"Looked up {cnt} tutorial(s) for '{topic}'.",
                    verified_facts={"tutorial_looked_up": True, "tutorial_topic": topic, "result_count": cnt}
                )
            return AuditReport(passed=False, reason="Tutorial lookup failed.")

        elif name in ("read_news", "get_news", "check_news", "search_news", "browser.read_news"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                topic = tool_output.get("topic") or params.get("topic", "technology")
                raw_param_topic = params.get("topic")
                if (raw_param_topic is not None and self._is_placeholder_query(raw_param_topic)) or self._is_placeholder_query(topic):
                    return AuditReport(
                        passed=False,
                        reason=f"Placeholder news topic '{raw_param_topic or topic}' rejected.",
                        suggested_recovery="Pass the real news topic from the user's request.",
                    )
                cnt = tool_output.get("count", 0)
                return AuditReport(
                    passed=True,
                    reason=f"Retrieved {cnt} news headline(s) for '{topic}'.",
                    verified_facts={"news_read": True, "news_topic": topic, "headline_count": cnt}
                )
            return AuditReport(passed=False, reason="News retrieval failed.")

        elif name in ("quick_answer", "ask_question", "instant_answer", "browser.quick_answer"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                raw_q = params.get("question") if "question" in params else params.get("query")
                if raw_q is not None and self._is_placeholder_query(raw_q):
                    return AuditReport(
                        passed=False,
                        reason=f"Placeholder question '{raw_q}' rejected.",
                        suggested_recovery="Pass the actual question from the user's request.",
                    )
                ans = tool_output.get("answer", "")
                return AuditReport(
                    passed=bool(ans),
                    reason=f"Quick answer retrieved: {ans[:80]}",
                    verified_facts={"quick_answer_found": True, "answer": ans}
                )
            return AuditReport(passed=False, reason="Quick answer lookup failed.")

        elif name in ("check_documentation", "check_docs", "search_docs", "lookup_docs", "browser.check_documentation"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                doc_url = tool_output.get("doc_url", "")
                topic = tool_output.get("topic") or params.get("topic", "")
                query = tool_output.get("query") if "query" in tool_output else params.get("query", "")
                if self._is_placeholder_query(topic) or (str(query or "").strip() != "" and self._is_placeholder_query(query)):
                    return AuditReport(
                        passed=False,
                        reason=f"Placeholder documentation parameters (topic='{topic}', query='{query}') rejected.",
                        suggested_recovery="Pass the real topic and query from the user's request.",
                    )
                return AuditReport(
                    passed=True,
                    reason=f"Checked documentation for '{topic}' ({doc_url}).",
                    verified_facts={"docs_checked": True, "doc_topic": topic, "doc_url": doc_url}
                )
            return AuditReport(passed=False, reason="Documentation check failed.")

        # =====================================================================
        # 3. Documents, Notes, Reports & Spreadsheets Auditing
        # =====================================================================
        elif name in ("find_documents", "search_documents", "documents.find"):
            return self.audit_file_search(params, tool_output)

        elif name in ("take_note", "create_note", "add_note", "save_note", "documents.take_note"):
            note_path = (tool_output.get("path") if isinstance(tool_output, dict) else None) or params.get("path", "")
            rep = self.audit_file_creation(str(note_path))
            if rep.passed:
                rep.verified_facts["note_saved"] = True
                rep.verified_facts["note_path"] = rep.verified_facts.get("created_file")
            return rep

        elif name in ("draft_report", "create_report", "write_report", "documents.draft_report"):
            rep_path = (tool_output.get("path") if isinstance(tool_output, dict) else None) or params.get("output_path", "")
            rep = self.audit_file_creation(str(rep_path))
            if rep.passed:
                rep.verified_facts["report_drafted"] = True
                rep.verified_facts["report_path"] = rep.verified_facts.get("created_file")
            return rep

        elif name in ("create_spreadsheet", "write_spreadsheet", "make_spreadsheet", "documents.create_spreadsheet"):
            if isinstance(tool_output, dict) and tool_output.get("success") is False:
                return AuditReport(
                    passed=False,
                    reason=str(tool_output.get("error") or "create_spreadsheet failed."),
                    suggested_recovery="Pass valid JSON headers and rows to create_spreadsheet.",
                )
            sp_path = (tool_output.get("path") if isinstance(tool_output, dict) else None) or params.get("path", "")
            rep = self.audit_file_creation(str(sp_path))
            if rep.passed:
                rep.verified_facts["spreadsheet_created"] = True
                rep.verified_facts["spreadsheet_path"] = rep.verified_facts.get("created_file")
            return rep

        elif name in ("update_spreadsheet", "documents.update_spreadsheet"):
            if isinstance(tool_output, dict) and tool_output.get("success") is False:
                return AuditReport(
                    passed=False,
                    reason=str(tool_output.get("error") or "update_spreadsheet failed."),
                    suggested_recovery="Retry update_spreadsheet with plain CSV rows (e.g. Widget, Hardware, 15) or valid JSON rows (e.g. [[\"Item\", \"Cat\", 10]]). Do NOT use create_file.",
                )
            sp_path = (tool_output.get("path") if isinstance(tool_output, dict) else None) or params.get("path", "")
            rep = self.audit_file_creation(str(sp_path))
            if rep.passed:
                created_p = Path(str(rep.verified_facts.get("created_file") or sp_path))
                if created_p.is_file() and created_p.suffix.lower() in (".csv", ".tsv"):
                    try:
                        delim = "\t" if created_p.suffix.lower() == ".tsv" else ","
                        with open(created_p, "r", encoding="utf-8", errors="replace") as fh:
                            for row in csv.reader(fh, delimiter=delim):
                                for cell in row:
                                    c_str = str(cell)
                                    if '["' in c_str or '"]' in c_str or "['" in c_str or "']" in c_str:
                                        return AuditReport(
                                            passed=False,
                                            reason=f"Spreadsheet '{created_p}' contains broken JSON fragment in cell: {c_str!r}.",
                                            suggested_recovery="Retry update_spreadsheet with plain CSV rows (e.g. Widget, Hardware, 15) or valid JSON rows (e.g. [[\"Item\", \"Cat\", 10]]). Do NOT use create_file.",
                                        )
                    except Exception:
                        pass
                rep.verified_facts["spreadsheet_updated"] = True
                rep.verified_facts["spreadsheet_created"] = True
                rep.verified_facts["spreadsheet_path"] = rep.verified_facts.get("created_file")
                if isinstance(tool_output, dict) and tool_output.get("totals"):
                    rep.verified_facts["spreadsheet_totals"] = tool_output["totals"]
            return rep

        elif name in ("create_presentation", "make_presentation", "documents.create_presentation"):
            pres_path = (tool_output.get("path") if isinstance(tool_output, dict) else None) or params.get("path", "")
            rep = self.audit_file_creation(str(pres_path))
            if rep.passed:
                rep.verified_facts["presentation_created"] = True
                if isinstance(tool_output, dict) and tool_output.get("slide_count") is not None:
                    rep.verified_facts["slide_count"] = int(tool_output["slide_count"])
            return rep

        elif name in ("read_spreadsheet", "view_spreadsheet", "documents.read_spreadsheet"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Read spreadsheet '{tool_output.get('path')}' ({tool_output.get('total_rows', 0)} rows).",
                    verified_facts={"spreadsheet_read": True, "row_count": tool_output.get("total_rows", 0)}
                )
            return AuditReport(passed=False, reason="Failed to read spreadsheet.")

        elif name in ("review_document", "inspect_document", "open_document", "documents.review_document"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Reviewed document '{tool_output.get('filename')}' ({tool_output.get('word_count', 0)} words).",
                    verified_facts={
                        "document_reviewed": True,
                        "reviewed_path": tool_output.get("path"),
                        "word_count": tool_output.get("word_count", 0)
                    }
                )
            return AuditReport(passed=False, reason="Document review failed.")

        # =====================================================================
        # 4. Messaging & Team Communication Auditing
        # =====================================================================
        elif name in (
            "open_discord", "discord", "launch_discord",
            "open_teams", "teams", "microsoft_teams", "launch_teams",
            "open_whatsapp", "whatsapp", "whatsapp_web", "launch_whatsapp",
            "open_slack", "slack", "launch_slack",
            "open_communication_channel", "open_communication", "open_channel", "open_chat"
        ):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                plat = tool_output.get("platform") or name.replace("open_", "").replace("launch_", "")
                disp = tool_output.get("display_name", plat.title())
                return AuditReport(
                    passed=True,
                    reason=f"Opened communication channel '{disp}' ({tool_output.get('url', '')}).",
                    verified_facts={
                        "communication_opened": plat,
                        f"{plat}_opened": True,
                        "window_focused": tool_output.get("window_focused", False)
                    }
                )
            return AuditReport(passed=False, reason=f"Failed to open communication channel '{name}'.")

        # =====================================================================
        # 5. Managing Files & Folders Auditing
        # =====================================================================
        elif name in ("create_file", "write_file"):
            raw_path = params.get("path") or params.get("file_path") or params.get("filename") or ""
            return self.audit_file_creation(str(raw_path))

        elif name in ("edit_file", "str_replace", "replace"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                raw_path = str(tool_output.get("path") or params.get("path") or params.get("file_path") or "")
                p = Path(raw_path).expanduser() if raw_path else None
                if p and p.is_file():
                    return AuditReport(
                        passed=True,
                        reason=f"Verified edited file '{p}' on disk.",
                        verified_facts={"file_edited": True, "edited_file": str(p), "last_action_edit_file": True},
                    )
            return AuditReport(
                passed=False,
                reason=str((tool_output or {}).get("error") if isinstance(tool_output, dict) else "edit_file failed."),
                suggested_recovery="Call edit_file(path='...', old_str='...', new_str='...').",
            )

        elif name in ("find_files", "search_files"):
            return self.audit_file_search(params, tool_output)

        elif name in ("organize_downloads", "clean_downloads", "sort_downloads"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                dl_dir = tool_output.get("directory", "")
                cnt = int(tool_output.get("moved_count", 0) or 0)
                cats = tool_output.get("categories", {})
                return AuditReport(
                    passed=Path(dl_dir).is_dir() if dl_dir else True,
                    reason=f"Organized {cnt} file(s) in '{dl_dir}' into {len(cats)} category folder(s).",
                    verified_facts={
                        "downloads_organized": True,
                        "moved_count": cnt,
                        "categories": list(cats.keys()),
                        "no_items_needed_moving": bool(tool_output.get("no_items_needed_moving", False)),
                    }
                )
            return AuditReport(passed=False, reason="Failed to organize Downloads folder.")

        elif name in ("rename_file", "rename_document", "rename"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                new_p = Path(tool_output.get("new_path", ""))
                old_p = Path(tool_output.get("old_path", ""))
                exists_now = new_p.exists() and not old_p.exists()
                return AuditReport(
                    passed=exists_now,
                    reason=f"Verified file renamed to '{new_p}'." if exists_now else "Rename target verification failed.",
                    verified_facts={"file_renamed": exists_now, "new_path": str(new_p), "old_path": str(old_p)}
                )
            return AuditReport(passed=False, reason="File rename failed.")

        elif name in ("move_file", "move_document", "move_to_dir") or (
            name == "move"
            and any(k in params for k in ("path", "src_path", "source", "dest_dir", "dest_dir_or_path", "dest_path", "destination"))
            and not ("x" in params and "y" in params)
        ):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                dest_p = Path(tool_output.get("dest_path", ""))
                exists_now = dest_p.exists()
                return AuditReport(
                    passed=exists_now,
                    reason=f"Verified file moved to '{dest_p}'." if exists_now else "Moved file not found at destination.",
                    verified_facts={"file_moved": exists_now, "dest_path": str(dest_p)}
                )
            return AuditReport(passed=False, reason="File move failed.")

        elif name in ("move_to_trash", "trash_file", "delete_to_trash"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                trash_p = Path(tool_output.get("trash_path", ""))
                return AuditReport(
                    passed=trash_p.exists(),
                    reason=f"Moved file safely to Trash at '{trash_p}'.",
                    verified_facts={"moved_to_trash": True, "trash_path": str(trash_p)}
                )
            return AuditReport(passed=False, reason="Failed to move file to Trash.")

        elif name in ("empty_trash", "clear_trash", "clean_trash"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                cnt = tool_output.get("removed_count", 0)
                return AuditReport(
                    passed=True,
                    reason=f"Emptied Trash safely ({cnt} item(s) removed).",
                    verified_facts={"trash_emptied": True, "removed_count": cnt}
                )
            return AuditReport(passed=False, reason="Failed to empty Trash.")

        elif name in ("create_folder", "mkdir", "make_dir"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                fp = Path(str(tool_output.get("path") or params.get("path") or ""))
                exists_dir = fp.is_dir()
                return AuditReport(
                    passed=exists_dir,
                    reason=f"Verified folder created at '{fp}'." if exists_dir else f"Folder '{fp}' does not exist.",
                    verified_facts={"folder_created": exists_dir, "folder_path": str(fp)},
                )
            return AuditReport(passed=False, reason="Failed to create folder.")

        # =====================================================================
        # 6. Calendars, Schedules, Reminders & To-Do Lists Auditing
        # =====================================================================
        elif name in ("check_schedule", "get_schedule", "review_calendar", "check_calendar", "list_events"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                m_cnt = tool_output.get("meeting_count", 0)
                return AuditReport(
                    passed=True,
                    reason=f"Checked schedule for {tool_output.get('date')}: {m_cnt} meeting(s).",
                    verified_facts={"schedule_checked": True, "meeting_count": m_cnt, "schedule_date": tool_output.get("date")}
                )
            return AuditReport(passed=False, reason="Failed to check schedule.")

        elif name in ("add_meeting", "schedule_meeting", "create_meeting", "add_event"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                ics_p = Path(tool_output.get("ics_path", ""))
                ics_ok = ics_p.is_file()
                return AuditReport(
                    passed=ics_ok,
                    reason=f"Added meeting '{tool_output.get('title')}' and verified .ics at '{ics_p}'.",
                    verified_facts={
                        "meeting_added": True,
                        "meeting_title": tool_output.get("title"),
                        "ics_path": str(ics_p)
                    }
                )
            return AuditReport(passed=False, reason="Failed to add meeting.")

        elif name in ("set_reminder", "add_reminder", "create_reminder", "remind_me"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Set reminder '{tool_output.get('title')}' for {tool_output.get('remind_at')}.",
                    verified_facts={"reminder_set": True, "reminder_title": tool_output.get("title")}
                )
            return AuditReport(passed=False, reason="Failed to set reminder.")

        elif name in ("list_todos", "get_todos", "check_todos", "review_todos"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Listed {tool_output.get('count', 0)} to-do item(s).",
                    verified_facts={"todos_listed": True, "todo_count": tool_output.get("count", 0)}
                )
            return AuditReport(passed=False, reason="Failed to list to-dos.")

        elif name in ("add_todo", "create_todo", "add_task", "new_todo"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Added to-do task '{tool_output.get('task')}'.",
                    verified_facts={"todo_added": True, "todo_id": tool_output.get("todo_id"), "todo_task": tool_output.get("task")}
                )
            return AuditReport(passed=False, reason="Failed to add to-do task.")

        elif name in ("complete_todo", "tick_todo", "finish_todo", "check_off_task", "mark_todo_done"):
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("completed") is True:
                return AuditReport(
                    passed=True,
                    reason=f"Ticked off completed task '{tool_output.get('task')}' ({tool_output.get('todo_id')}).",
                    verified_facts={
                        "todo_completed": True,
                        "completed_todo_id": tool_output.get("todo_id"),
                        "completed_task": tool_output.get("task")
                    }
                )
            return AuditReport(passed=False, reason="Failed to mark to-do task as completed.")

        # =====================================================================
        # 7. Media Playback, Podcasts, Ambient & Local Media Auditing
        # =====================================================================
        elif name == "open_app":
            app = params.get("app_name") or params.get("app") or ""
            return self.audit_app_launch(str(app), tool_output)

        elif name in ("open_spotify", "spotify", "play_spotify"):
            return self._audit_media_dispatch(
                tool_output=tool_output,
                open_fact_key="spotify_opened",
                query_fact_key="spotify_query",
                query=str((tool_output.get("query") if isinstance(tool_output, dict) else None) or params.get("query") or params.get("q") or ""),
                label="Spotify",
            )

        elif name in ("open_youtube", "youtube", "play_youtube", "search_youtube"):
            return self._audit_media_dispatch(
                tool_output=tool_output,
                open_fact_key="youtube_opened",
                query_fact_key="youtube_query",
                query=str((tool_output.get("query") if isinstance(tool_output, dict) else None) or params.get("query") or params.get("q") or ""),
                label="YouTube",
                extra_facts={"browser_opened": True},
            )

        elif name in ("play_podcast", "stream_podcast", "open_podcast"):
            return self._audit_media_dispatch(
                tool_output=tool_output,
                open_fact_key="podcast_opened",
                query_fact_key="podcast_query",
                query=str((tool_output.get("query") if isinstance(tool_output, dict) else None) or params.get("query") or ""),
                label="podcast",
                play_fact_key="podcast_playing",
                extra_facts={"media_opened": True},
            )

        elif name in ("play_ambient_sound", "stream_ambient", "play_ambient", "ambient_sound"):
            return self._audit_media_dispatch(
                tool_output=tool_output,
                open_fact_key="ambient_opened",
                query_fact_key="sound_type",
                query=str((tool_output.get("sound_type") if isinstance(tool_output, dict) else None) or params.get("sound_type") or ""),
                label="ambient sound",
                play_fact_key="ambient_playing",
                extra_facts={"media_opened": True},
            )

        elif name in ("play_local_media", "open_media_player", "play_local_music", "play_local"):
            return self._audit_local_media(params, tool_output)

        elif name in ("verify_audio_playback", "verify_audio", "check_audio", "check_sound", "verify_sound", "is_playing", "audio_status"):
            q = params.get("query") or params.get("media") or params.get("expected") or ""
            return self.verify_audio_playback(str(q))

        # =====================================================================
        # Window Focus, Screenshot, Wait, Bash & GUI Primitives
        # =====================================================================
        elif name in ("focus_window", "activate_window", "window_focus", "switch_window"):
            q = params.get("query") or params.get("name") or params.get("app") or ""
            ok = bool(tool_output.get("success", True) if isinstance(tool_output, dict) else tool_output)
            return AuditReport(
                passed=ok,
                reason=f"Target window '{q}' brought to front and input focused." if ok else f"Window '{q}' could not be focused.",
                verified_facts={"window_focused": q or True}
            )

        elif name in ("take_screenshot", "screenshot", "capture_screen"):
            has_img = isinstance(tool_output, dict) and bool(tool_output.get("base64_image") or tool_output.get("path"))
            return AuditReport(
                passed=has_img,
                reason="Screen captured and visual canvas ground truth generated.",
                verified_facts={"screenshot_taken": True}
            )

        elif name in ("wait", "sleep", "pause", "delay"):
            sec = params.get("seconds") or params.get("duration") or 2.0
            try:
                sec_val = float(sec)
            except Exception:
                sec_val = 2.0
            return AuditReport(
                passed=True,
                reason=f"Waited {sec_val:.1f}s for UI/page load.",
                verified_facts={"ui_waited": True, "wait_duration": sec_val, "wait_tick": True}
            )

        elif name in ("bash", "run_command", "terminal", "shell", "exec", "run_bash_command", "bash_command"):
            cmd = params.get("command") or params.get("cmd") or ""
            return self.audit_bash_command(str(cmd), tool_output)

        elif name in ("move", "click", "double_click", "right_click", "type_text", "press_key", "hotkey"):
            return self.audit_gui_action(name, params, tool_output, context=context)

        # =====================================================================
        # 8. Extended Daily Workflows (Git, Packages, Backups, Images, Calls,
        #    Chat, Timers, Passwords, Shopping, Banking, Games)
        # =====================================================================
        elif name == "git_status":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Checked git status on branch '{tool_output.get('branch', '')}'.",
                    verified_facts={"git_status_checked": True, "git_branch": tool_output.get("branch", "")},
                )
            return AuditReport(passed=False, reason="git_status failed.")

        elif name == "git_commit":
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("commit_hash"):
                return AuditReport(
                    passed=True,
                    reason=f"Committed git changes ({tool_output.get('commit_hash')}).",
                    verified_facts={"git_committed": True, "commit_hash": tool_output.get("commit_hash")},
                )
            return AuditReport(passed=False, reason=str((tool_output or {}).get("error") if isinstance(tool_output, dict) else "git_commit failed."))

        elif name == "git_push":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Pushed commits to {tool_output.get('remote', 'origin')}/{tool_output.get('branch', '')}.",
                    verified_facts={"git_pushed": True, "git_remote": tool_output.get("remote")},
                )
            return AuditReport(passed=False, reason=str((tool_output or {}).get("error") if isinstance(tool_output, dict) else "git_push failed."))

        elif name in ("search_package", "lookup_package", "find_package"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Searched package '{tool_output.get('query', '')}'.",
                    verified_facts={"package_searched": True, "package_query": tool_output.get("query", "")},
                )
            return AuditReport(passed=False, reason="Package search failed.")

        elif name == "download_package":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Downloaded package '{tool_output.get('package', '')}'.",
                    verified_facts={"package_downloaded": True, "downloaded_files": tool_output.get("downloaded_files", [])},
                )
            return AuditReport(passed=False, reason="Package download failed.")

        elif name == "install_package":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Installed package '{tool_output.get('package', '')}'.",
                    verified_facts={"package_installed": True, "installed_package": tool_output.get("package", "")},
                )
            return AuditReport(passed=False, reason="Package install failed.")

        elif name == "backup_files":
            arch_path = (tool_output.get("archive_path") if isinstance(tool_output, dict) else None) or params.get("dest_archive", "")
            rep = self.audit_file_creation(str(arch_path))
            if rep.passed and isinstance(tool_output, dict):
                rep.verified_facts["backup_created"] = True
                rep.verified_facts["archive_path"] = rep.verified_facts.get("created_file")
                rep.verified_facts["backup_file_count"] = tool_output.get("file_count", 0)
            return rep

        elif name in ("run_system_update", "system_update"):
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Ran system update ({tool_output.get('manager', 'apt')}).",
                    verified_facts={"system_updated": True},
                )
            return AuditReport(passed=False, reason="System update failed.")

        elif name == "edit_image":
            out_p = (tool_output.get("output_path") if isinstance(tool_output, dict) else None) or params.get("output_path", "")
            rep = self.audit_file_creation(str(out_p))
            if rep.passed and isinstance(tool_output, dict):
                rep.verified_facts["image_edited"] = True
                rep.verified_facts["output_path"] = rep.verified_facts.get("created_file")
                rep.verified_facts["output_size"] = tool_output.get("output_size")
            return rep

        elif name == "join_video_call":
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("joined"):
                plat = tool_output.get("platform") or params.get("platform") or ""
                meeting_id = tool_output.get("meeting_id") or params.get("meeting_id_or_url") or params.get("meeting_id") or ""
                vc_facts: Dict[str, Any] = {
                    "video_call_joined": True,
                    "video_platform": str(plat).strip().lower(),
                    "video_meeting_id": str(meeting_id).strip(),
                }
                obj_text = str((context or {}).get("objective") or (context or {}).get("goal") or "").strip()
                if obj_text:
                    vc_mismatch = self._verify_video_call_match(obj_text, vc_facts)
                    if vc_mismatch:
                        vc_facts["video_call_joined"] = False
                        return AuditReport(
                            passed=False,
                            reason=vc_mismatch,
                            suggested_recovery="Retry join_video_call with the requested platform and meeting_id_or_url.",
                            verified_facts=vc_facts,
                        )
                return AuditReport(
                    passed=True,
                    reason=f"Joined video call on {plat}.",
                    verified_facts=vc_facts,
                )
            return AuditReport(passed=False, reason="Failed to join video call.")

        elif name == "send_chat_message":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                is_draft = tool_output.get("status") == "draft"
                facts = {
                    "chat_drafted": is_draft,
                    "chat_sent": not is_draft,
                    "sent": bool(tool_output.get("sent", False)),
                }
                if is_draft and tool_output.get("draft_path"):
                    facts["draft_path"] = tool_output["draft_path"]
                return AuditReport(
                    passed=True,
                    reason=f"Chat message {'drafted' if is_draft else 'sent'} on {tool_output.get('platform')}.",
                    verified_facts=facts,
                )
            return AuditReport(passed=False, reason="Chat message failed.")

        elif name == "set_timer":
            if isinstance(tool_output, dict) and tool_output.get("success") and float(tool_output.get("minutes", 0) or 0) > 0:
                return AuditReport(
                    passed=True,
                    reason=f"Started {tool_output.get('minutes')}m timer '{tool_output.get('label', 'Timer')}'.",
                    verified_facts={"timer_started": True, "timer_minutes": tool_output.get("minutes")},
                )
            return AuditReport(passed=False, reason="Failed to start timer with positive duration.")

        elif name == "lookup_password_entry":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Looked up masked vault entry for '{tool_output.get('service')}'.",
                    verified_facts={"password_looked_up": True, "password_masked": True},
                )
            return AuditReport(passed=False, reason="Vault entry lookup failed.")

        elif name == "login_account":
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("authenticated"):
                return AuditReport(
                    passed=True,
                    reason=f"Logged into '{tool_output.get('service')}'.",
                    verified_facts={"account_logged_in": True, "service": tool_output.get("service")},
                )
            return AuditReport(passed=False, reason="Account login failed.")

        elif name == "compare_prices":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                cnt = int(tool_output.get("count", 0) or 0)
                if cnt < 1:
                    return AuditReport(
                        passed=False,
                        reason=f"Price comparison for '{tool_output.get('query')}' returned 0 offers.",
                        verified_facts={"prices_compared": False, "result_count": 0},
                        suggested_recovery="Use a clean product query (spaces instead of underscores) to find matching offers.",
                    )
                return AuditReport(
                    passed=True,
                    reason=f"Compared prices for '{tool_output.get('query')}' ({cnt} offers).",
                    verified_facts={
                        "prices_compared": True,
                        "result_count": cnt,
                        "price_offers": tool_output.get("offers", []),
                        "lowest_price": tool_output.get("lowest_price"),
                    },
                )
            return AuditReport(passed=False, reason="Price comparison failed.")

        elif name == "checkout_order":
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("order_placed"):
                return AuditReport(
                    passed=True,
                    reason=f"Placed order {tool_output.get('order_id')} at {tool_output.get('merchant')}.",
                    verified_facts={"order_checked_out": True, "order_id": tool_output.get("order_id")},
                )
            return AuditReport(passed=False, reason="Checkout order failed.")

        elif name == "check_bank_balance":
            if isinstance(tool_output, dict) and tool_output.get("success"):
                return AuditReport(
                    passed=True,
                    reason=f"Checked {tool_output.get('account')} balance.",
                    verified_facts={"bank_balance_checked": True, "bank_account": tool_output.get("account")},
                )
            return AuditReport(passed=False, reason="Bank balance check failed.")

        elif name == "pay_bill":
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("paid"):
                return AuditReport(
                    passed=True,
                    reason=f"Paid bill to '{tool_output.get('payee')}'.",
                    verified_facts={"bill_paid": True, "remaining_balance": tool_output.get("remaining_balance")},
                )
            return AuditReport(passed=False, reason="Bill payment failed.")

        elif name == "launch_game":
            if isinstance(tool_output, dict) and tool_output.get("success") and tool_output.get("launched"):
                return AuditReport(
                    passed=True,
                    reason=f"Launched game '{tool_output.get('game')}'.",
                    verified_facts={"game_launched": True, "game": tool_output.get("game")},
                )
            return AuditReport(passed=False, reason="Game launch failed.")

        # Fallback / Generic
        success = bool(tool_output.get("success", True) if isinstance(tool_output, dict) else tool_output is not None)
        return AuditReport(
            passed=success,
            reason=f"Action '{tool_name}' executed (no specialized audit rule).",
            verified_facts={f"last_action_{name}": success}
        )

    def audit_email_draft(self, params: Dict[str, Any], tool_output: Any) -> AuditReport:
        """
        Verifies that an email was saved strictly as a draft on disk and was NEVER sent.
        """
        if not isinstance(tool_output, dict):
            return AuditReport(passed=False, reason="Invalid email draft output.")

        if tool_output.get("blocked") or tool_output.get("sent") is True:
            return AuditReport(
                passed=False,
                reason=tool_output.get("error") or "SAFETY POLICY VIOLATION: Attempted to send email.",
                verified_facts={"email_send_blocked": True, "sent": False},
                suggested_recovery="Call draft_email without send=True."
            )

        if not tool_output.get("success"):
            return AuditReport(
                passed=False,
                reason=tool_output.get("error", "Draft creation failed."),
                suggested_recovery=(
                    "Pass explicit <parameter=to>, <parameter=subject>, and <parameter=body> "
                    "inside <tool_call><function=draft_email>...</function></tool_call>."
                ),
            )

        draft_path = tool_output.get("draft_path", "")
        p = Path(draft_path) if draft_path else None
        if p and p.is_file() and p.stat().st_size > 0:
            return AuditReport(
                passed=True,
                reason=f"Verified email draft to '{tool_output.get('to')}' saved at '{p}' (sent=False).",
                verified_facts={
                    "email_drafted": True,
                    "draft_path": str(p),
                    "email_to": tool_output.get("to"),
                    "email_subject": tool_output.get("subject"),
                    "sent": False
                }
            )

        return AuditReport(
            passed=False,
            reason="Draft file was not found on disk.",
            suggested_recovery="Check draft storage directory permissions."
        )

    def audit_file_creation(self, raw_path: str, min_bytes: int = 1) -> AuditReport:
        """Verifies if the specified file actually exists on disk and is non-empty."""
        if not raw_path:
            return AuditReport(
                passed=False,
                reason="File path was empty or unspecified.",
                suggested_recovery="Specify a valid path parameter (e.g. presentation.html)."
            )

        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            candidates = [self.default_work_dir / p, Path.cwd() / p, p.resolve()]
        else:
            candidates = [p]

        for cand in candidates:
            if cand.is_file():
                try:
                    size = cand.stat().st_size
                    if size >= min_bytes:
                        return AuditReport(
                            passed=True,
                            reason=f"File verified on disk at '{cand}' ({size} bytes).",
                            verified_facts={"created_file": str(cand), "file_size": size}
                        )
                    else:
                        return AuditReport(
                            passed=False,
                            reason=f"File '{cand}' exists but is empty (0 bytes).",
                            suggested_recovery="Write non-empty content to the file."
                        )
                except Exception as e:
                    return AuditReport(passed=False, reason=f"Could not inspect '{cand}': {e}")

        return AuditReport(
            passed=False,
            reason=f"File '{raw_path}' was not found on disk after creation.",
            suggested_recovery="Check target directory permissions or use an absolute path."
        )

    def audit_file_search(self, params: Dict[str, Any], output: Any) -> AuditReport:
        """Verifies file or document search results."""
        if not isinstance(output, dict):
            return AuditReport(passed=False, reason="Invalid file search output structure.")

        files = output.get("files", [])
        pattern = params.get("pattern") or params.get("query") or "*"
        if files:
            latest = files[0]
            return AuditReport(
                passed=True,
                reason=f"Found {len(files)} file(s) matching '{pattern}'. Latest: {latest}",
                verified_facts={"found_files": files, "latest_file": latest}
            )
        else:
            return AuditReport(
                passed=True,
                reason=f"File search completed with 0 matches for '{pattern}'.",
                verified_facts={"found_files": [], "latest_file": None},
                suggested_recovery="Broaden search pattern or check alternative directories."
            )

    @staticmethod
    def _is_placeholder_query(val: Any) -> bool:
        """Returns True when a search/doc parameter is empty or literal template placeholder text."""
        s = str(val or "").strip().lower()
        if not s:
            return True
        if s in {
            "query", "topic", "topic, query", "topic,query",
            "question", "search", "search_query", "search query",
            "doc_topic", "tutorial_topic", "...", "none", "null", "n/a",
        }:
            return True
        if (s.startswith("<") and s.endswith(">")) or (s.startswith("[") and s.endswith("]")):
            return True
        return False

    def audit_web_search(self, params: Dict[str, Any], output: Any) -> AuditReport:
        """Verifies web search results."""
        if not isinstance(output, dict):
            return AuditReport(passed=False, reason="Web search output is not a dictionary.")

        results = output.get("results", [])
        query = params.get("query", "")
        if self._is_placeholder_query(query):
            return AuditReport(
                passed=False,
                reason=f"Placeholder web search query '{query}' rejected.",
                suggested_recovery="Pass the real search query from the user's request.",
            )
        if results:
            first_title = results[0].get("title", "")
            return AuditReport(
                passed=True,
                reason=f"Web search for '{query}' returned {len(results)} live results.",
                verified_facts={"search_query": query, "result_count": len(results), "top_result": first_title}
            )
        else:
            return AuditReport(
                passed=True,
                reason=f"Web search for '{query}' returned 0 live results.",
                verified_facts={"search_query": query, "result_count": 0},
                suggested_recovery="Try refining or shortening the search query keywords."
            )

    @staticmethod
    def _tool_output_failed(tool_output: Any) -> tuple[bool, str]:
        """Returns (True, error_reason) if tool_output explicitly indicates failure or policy block."""
        if tool_output is False:
            return True, "Tool returned False."
        if isinstance(tool_output, dict):
            if tool_output.get("blocked_by_policy") or tool_output.get("requires_confirmation"):
                return True, str(tool_output.get("error") or "Action blocked by safety policy.")
            if tool_output.get("success") is False:
                return True, str(tool_output.get("error") or tool_output.get("stderr") or "Tool reported failure.")
            if tool_output.get("error"):
                return True, str(tool_output.get("error"))
        return False, ""

    def _audit_media_dispatch(
        self,
        *,
        tool_output: Any,
        open_fact_key: str,
        query_fact_key: str,
        query: str,
        label: str,
        play_fact_key: Optional[str] = None,
        extra_facts: Optional[Dict[str, Any]] = None,
    ) -> AuditReport:
        """
        Audits media/browser dispatch tools without rubber-stamping playback.
        Explicitly distinguishes url_opened_only from verified audio playback.
        """
        if not isinstance(tool_output, dict) or tool_output.get("success") is not True or tool_output.get("error"):
            err = tool_output.get("error") if isinstance(tool_output, dict) else "Invalid or failed tool output."
            return AuditReport(
                passed=False,
                reason=f"Failed to open {label}: {err or 'tool_output did not report success=True'}",
                verified_facts={open_fact_key: False, "playback_verified": False},
            )

        playback_verified = bool(
            tool_output.get("audio_verified")
            or tool_output.get("playback_verified")
            or tool_output.get("audio_playing")
        )
        facts: Dict[str, Any] = {
            open_fact_key: True,
            query_fact_key: query,
            "url_opened_only": not playback_verified,
            "playback_verified": playback_verified,
        }
        if extra_facts:
            facts.update(extra_facts)
        if tool_output.get("platform"):
            facts["platform"] = tool_output.get("platform")
        if tool_output.get("url"):
            facts["opened_url"] = str(tool_output.get("url"))
        if "needs_visual_handoff" in tool_output:
            facts["needs_visual_handoff"] = bool(tool_output.get("needs_visual_handoff"))
        if tool_output.get("playback_dispatches"):
            facts["playback_dispatches"] = tool_output["playback_dispatches"]
        if tool_output.get("playback_pending"):
            facts["playback_pending"] = True
        if playback_verified:
            facts["playback_evidence"] = tool_output.get("playback_evidence") or "media_tool"
            facts["audio_playing"] = True
            facts["audio_verified"] = True
            facts["playback_started"] = True
            if play_fact_key:
                facts[play_fact_key] = True
            return AuditReport(
                passed=True,
                reason=f"Verified {label} playback for '{query}'.",
                verified_facts=facts,
            )

        return AuditReport(
            passed=True,
            reason=f"Opened {label} interface/URL only (url_opened_only=True; playback not yet verified).",
            verified_facts=facts,
            suggested_recovery="Click play if needed and run verify_audio_playback to verify audio output.",
        )

    def _audit_local_media(self, params: Dict[str, Any], tool_output: Any) -> AuditReport:
        """Audits local media player launch without rubber-stamping audio playback."""
        if not isinstance(tool_output, dict) or tool_output.get("success") is not True or tool_output.get("error"):
            err = tool_output.get("error") if isinstance(tool_output, dict) else "Invalid or failed tool output."
            return AuditReport(
                passed=False,
                reason=f"Failed to launch local media: {err or 'tool_output did not report success=True'}",
                verified_facts={"local_media_launched": False, "playback_verified": False},
            )

        media_file = tool_output.get("media_file") or params.get("file_or_query")
        if media_file:
            p = Path(str(media_file)).expanduser()
            if not p.is_file():
                return AuditReport(
                    passed=False,
                    reason=f"Local media file '{media_file}' does not exist on disk.",
                    verified_facts={"local_media_launched": False, "media_file": str(media_file), "playback_verified": False},
                )

        playback_verified = bool(
            tool_output.get("audio_verified")
            or tool_output.get("playback_verified")
            or tool_output.get("audio_playing")
        )
        facts: Dict[str, Any] = {
            "local_media_launched": True,
            "media_file": media_file,
            "player": tool_output.get("player"),
            "url_opened_only": False,
            "playback_verified": playback_verified,
        }
        if playback_verified:
            facts["local_media_playing"] = True
            facts["audio_playing"] = True
            facts["audio_verified"] = True
            facts["playback_started"] = True
            return AuditReport(
                passed=True,
                reason=f"Verified local media playback via '{tool_output.get('player')}'.",
                verified_facts=facts,
            )

        return AuditReport(
            passed=True,
            reason=f"Launched local media player '{tool_output.get('player')}' (playback not yet audio-verified).",
            verified_facts=facts,
            suggested_recovery="Run verify_audio_playback to verify active audio output.",
        )

    def verify_audio_playback(self, expected_query: str = "") -> AuditReport:
        """
        Inspects PulseAudio / PipeWire sink-inputs to verify active non-corked audio playback.
        Checks pulse.corked == 'false' and matches media.name / application.name if query is given.
        """
        try:
            env = dict(os.environ)
            if "XDG_RUNTIME_DIR" not in env:
                uid = os.getuid() if hasattr(os, "getuid") else 1000
                env["XDG_RUNTIME_DIR"] = f"/run/user/{uid}"
            if "PULSE_SERVER" not in env and os.path.exists(f"{env['XDG_RUNTIME_DIR']}/pulse/native"):
                env["PULSE_SERVER"] = f"unix:{env['XDG_RUNTIME_DIR']}/pulse/native"

            res = subprocess.run(
                ["pactl", "list", "sink-inputs"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
                env=env
            )
            if res.returncode != 0 or not res.stdout.strip():
                return AuditReport(
                    passed=False,
                    reason="Could not inspect PulseAudio/PipeWire sink-inputs or no audio sinks available.",
                    verified_facts={"audio_playing": False, "audio_verified": False},
                    suggested_recovery="Ensure audio server (pipewire/pulseaudio) is active."
                )

            blocks = res.stdout.split("Sink Input #")
            active_streams: List[Dict[str, str]] = []
            for b in blocks:
                if not b.strip():
                    continue
                is_corked = True
                if 'pulse.corked = "false"' in b or "Corked: no" in b:
                    is_corked = False

                app_m = re.search(r'application\.name\s*=\s*"([^"]+)"', b)
                media_m = re.search(r'media\.name\s*=\s*"([^"]+)"', b)
                app_name = app_m.group(1) if app_m else "Unknown"
                media_name = media_m.group(1) if media_m else "Unknown"

                if not is_corked:
                    active_streams.append({"app": app_name, "media": media_name})

            if active_streams:
                clean_q = expected_query.strip().lower()
                matched: Optional[Dict[str, str]] = None
                if clean_q:
                    for s in active_streams:
                        if clean_q in s["media"].lower() or clean_q in s["app"].lower():
                            matched = s
                            break
                    if matched is None:
                        return AuditReport(
                            passed=False,
                            reason=f"Active audio streams found, but none matched expected query '{expected_query}'.",
                            verified_facts={
                                "audio_playing": False,
                                "audio_verified": False,
                                "active_streams": active_streams,
                            },
                            suggested_recovery=f"Play media matching '{expected_query}' and retry verify_audio_playback.",
                        )
                else:
                    matched = active_streams[0]

                return AuditReport(
                    passed=True,
                    reason=f"Active audio streaming verified: '{matched['media']}' via {matched['app']} (pulse.corked=false).",
                    verified_facts={
                        "audio_playing": True,
                        "audio_verified": True,
                        "playback_verified": True,
                        "playback_started": True,
                        "url_opened_only": False,
                        "media_name": matched["media"],
                        "application": matched["app"],
                        "active_streams": active_streams
                    }
                )

            return AuditReport(
                passed=False,
                reason="Audio sink is currently paused or corked (pulse.corked=true).",
                verified_facts={
                    "audio_playing": False,
                    "audio_verified": False,
                    "audio_corked": True,
                    "corked_only": True,
                },
                suggested_recovery="Dispatch play action or click play button to start audio streaming."
            )
        except Exception as e:
            return AuditReport(
                passed=False,
                reason=f"Audio inspection failed: {e}",
                verified_facts={"audio_playing": False, "audio_verified": False},
            )

    def audit_app_launch(self, app_name: str, tool_output: Any) -> AuditReport:
        """Verifies whether the application or process is active in the OS."""
        clean_app = app_name.strip().lower()
        if not clean_app:
            return AuditReport(passed=False, reason="App name was empty.")

        failed, err = self._tool_output_failed(tool_output)
        if failed:
            return AuditReport(
                passed=False,
                reason=f"Application launch failed for '{clean_app}': {err}",
                verified_facts={"app_launched": False, "is_active": False, "process_active": False},
            )

        if clean_app.startswith("http://") or clean_app.startswith("https://"):
            return AuditReport(
                passed=True,
                reason=f"Launched URL '{clean_app}'.",
                verified_facts={"opened_url": clean_app, "url_opened_only": True}
            )

        is_running = self._is_process_active(clean_app)
        if is_running:
            return AuditReport(
                passed=True,
                reason=f"Application '{clean_app}' is running in the process tree.",
                verified_facts={"app_running": clean_app, "is_active": True, "process_active": True}
            )

        if isinstance(tool_output, dict) and tool_output.get("success") is True:
            return AuditReport(
                passed=True,
                reason=f"Launch signal dispatched for '{clean_app}' (process not yet confirmed active).",
                verified_facts={"app_launched": clean_app, "is_active": False, "process_active": False}
            )

        return AuditReport(
            passed=False,
            reason=f"Application '{clean_app}' was not found running.",
            verified_facts={"app_launched": False, "is_active": False, "process_active": False},
            suggested_recovery=f"Verify if '{clean_app}' is installed or check executable name."
        )

    def audit_bash_command(self, cmd: str, tool_output: Any) -> AuditReport:
        """Verifies bash command return status strictly without faking exit_code=0."""
        safe_cmd = str(redact_secrets(cmd))
        if not isinstance(tool_output, dict):
            return AuditReport(
                passed=False,
                reason="Shell command did not return a structured dictionary output.",
                verified_facts={"command": safe_cmd, "exit_code": None},
                suggested_recovery="Ensure terminal tool returns a dictionary with exit_code/return_code.",
            )

        exit_code = tool_output.get("exit_code")
        if exit_code is None:
            exit_code = tool_output.get("return_code")

        if tool_output.get("blocked_by_policy") or tool_output.get("requires_confirmation"):
            err = str(redact_secrets(tool_output.get("error") or "Command blocked by safety policy."))
            return AuditReport(
                passed=False,
                reason=err,
                verified_facts={"command": safe_cmd, "exit_code": exit_code, "blocked_by_policy": True},
            )

        if tool_output.get("success") is False or tool_output.get("error"):
            stderr = str(redact_secrets(tool_output.get("stderr") or tool_output.get("error") or tool_output.get("output") or ""))
            code_label = exit_code if exit_code is not None else "unknown"
            return AuditReport(
                passed=False,
                reason=f"Shell command failed with exit code {code_label}: {stderr[:200]}",
                verified_facts={"command": safe_cmd, "exit_code": exit_code},
                suggested_recovery="Fix command syntax or check required flags."
            )

        if exit_code is not None:
            if exit_code == 0:
                return AuditReport(
                    passed=True,
                    reason="Shell command completed with exit code 0.",
                    verified_facts={"command": safe_cmd, "exit_code": 0}
                )
            stderr = str(redact_secrets(tool_output.get("stderr") or tool_output.get("output") or ""))
            return AuditReport(
                passed=False,
                reason=f"Shell command failed with exit code {exit_code}: {stderr[:200]}",
                verified_facts={"command": safe_cmd, "exit_code": exit_code},
                suggested_recovery="Fix command syntax or check required flags."
            )

        if tool_output.get("success") is True:
            return AuditReport(
                passed=True,
                reason="Shell command reported success=True.",
                verified_facts={"command": safe_cmd, "exit_code": None}
            )

        return AuditReport(
            passed=False,
            reason="Shell command output lacked exit_code/return_code and success=True.",
            verified_facts={"command": safe_cmd, "exit_code": None},
            suggested_recovery="Inspect command output and exit status."
        )

    def audit_gui_action(
        self,
        action_name: str,
        params: Dict[str, Any],
        tool_output: Any,
        context: Optional[Dict[str, Any]] = None,
    ) -> AuditReport:
        """Verifies GUI events (cursor move, click, typing, key press) and redacts typed secrets."""
        failed, err = self._tool_output_failed(tool_output)
        if failed:
            return AuditReport(
                passed=False,
                reason=f"GUI action '{action_name}' failed: {err}",
                verified_facts={f"gui_{action_name}": False},
            )

        facts: Dict[str, Any] = {f"gui_{action_name}": True}

        if action_name == "move":
            raw_x = params.get("x")
            raw_y = params.get("y")
            if raw_x is None or raw_y is None:
                return AuditReport(
                    passed=False,
                    reason="GUI 'move' requires explicit (x, y) coordinates.",
                    verified_facts={f"gui_{action_name}": False},
                )
            try:
                x = int(raw_x)
                y = int(raw_y)
            except (TypeError, ValueError):
                return AuditReport(
                    passed=False,
                    reason=f"Invalid 'move' coordinates: ({raw_x}, {raw_y}).",
                    verified_facts={f"gui_{action_name}": False},
                )
            if x < 0 or y < 0:
                return AuditReport(
                    passed=False,
                    reason=f"Out-of-bounds 'move' coordinates: ({x}, {y}).",
                    verified_facts={f"gui_{action_name}": False},
                )
            facts["cursor_moved"] = True
            facts["cursor_x"] = x
            facts["cursor_y"] = y
            return AuditReport(
                passed=True,
                reason=f"Cursor moved smoothly to ({x}, {y}) on display canvas.",
                verified_facts=facts
            )

        elif action_name in ("click", "double_click", "right_click"):
            x = params.get("x")
            y = params.get("y")
            target = params.get("target") or params.get("element_description") or params.get("label") or params.get("element")
            if x is not None or y is not None:
                if x is None or y is None:
                    return AuditReport(
                        passed=False,
                        reason=f"GUI '{action_name}' has incomplete coordinates: x={x}, y={y}.",
                        verified_facts={f"gui_{action_name}": False},
                    )
                try:
                    ix, iy = int(x), int(y)
                except (TypeError, ValueError):
                    return AuditReport(
                        passed=False,
                        reason=f"GUI '{action_name}' has invalid coordinates: ({x}, {y}).",
                        verified_facts={f"gui_{action_name}": False},
                    )
                if ix < 0 or iy < 0:
                    return AuditReport(
                        passed=False,
                        reason=f"GUI '{action_name}' coordinates out of bounds: ({ix}, {iy}).",
                        verified_facts={f"gui_{action_name}": False},
                    )
                facts["click_coords"] = (ix, iy)
                facts["cursor_moved"] = True
                facts["cursor_x"] = ix
                facts["cursor_y"] = iy
                if target:
                    facts["click_target"] = str(target)
                return AuditReport(
                    passed=True,
                    reason=f"GUI action '{action_name}' dispatched at ({ix}, {iy}).",
                    verified_facts=facts
                )
            if target and str(target).strip():
                facts["click_target"] = str(target).strip()
                return AuditReport(
                    passed=True,
                    reason=f"GUI action '{action_name}' dispatched on target '{facts['click_target']}'.",
                    verified_facts=facts
                )
            return AuditReport(
                passed=False,
                reason=f"GUI '{action_name}' requires valid (x, y) coordinates or a non-empty target label.",
                verified_facts={f"gui_{action_name}": False},
            )

        elif action_name == "type_text":
            safe_params = redact_secrets(params)
            if params.get("sensitive") or SafetyPolicy.is_sensitive_context(context, "type_text", params):
                text = "[REDACTED]"
                facts["sensitive_redacted"] = True
            else:
                text = str(safe_params.get("text") or safe_params.get("query") or "")
                text = str(redact_secrets(text))
            facts["text_typed"] = text
            return AuditReport(
                passed=True,
                reason=f"Typed '{text}' into active input element.",
                verified_facts=facts
            )

        elif action_name == "press_key":
            key = str(params.get("key") or "enter")
            facts["key_pressed"] = key
            return AuditReport(
                passed=True,
                reason=f"Dispatched keystroke '{key}'.",
                verified_facts=facts
            )

        elif action_name == "hotkey":
            keys = params.get("keys") or [k for k in (params.get("key1"), params.get("key2"), params.get("key3")) if k]
            facts["hotkey_pressed"] = list(keys) if isinstance(keys, (list, tuple)) else keys
            return AuditReport(
                passed=True,
                reason=f"Dispatched hotkey {facts['hotkey_pressed']}.",
                verified_facts=facts
            )

        return AuditReport(
            passed=True,
            reason=f"GUI action '{action_name}' dispatched successfully.",
            verified_facts=facts
        )

    @staticmethod
    def _verify_video_call_match(text: str, verified_facts: Dict[str, Any]) -> Optional[str]:
        """Returns mismatch reason if video_platform or video_meeting_id contradicts text, else None."""
        low = (text or "").lower()
        plat = str(verified_facts.get("video_platform", "")).strip().lower()
        mid = str(verified_facts.get("video_meeting_id", "")).strip().lower()

        req_plat: Optional[str] = None
        for p_kw in ("zoom", "teams", "jitsi"):
            if re.search(rf"\b{p_kw}\b", low):
                req_plat = p_kw
                break
        if req_plat is None and ("google meet" in low or re.search(r"\bmeet\b", low)):
            req_plat = "meet"
        if req_plat and req_plat not in plat:
            return (
                f"Video call platform mismatch: requested '{req_plat}', got '{plat or 'none'}'. "
                "Retry join_video_call with the requested platform."
            )

        m_url = re.search(r"https?://\S+", text or "")
        if m_url:
            req_id = m_url.group(0).rstrip(".,;)").lower()
            if req_id not in mid:
                return (
                    f"Video call URL mismatch: requested '{req_id}', got '{mid or 'none'}'. "
                    "Retry join_video_call with the requested meeting_id_or_url."
                )
        else:
            m_id = re.search(r"\b([a-zA-Z0-9]{2,}(?:-[a-zA-Z0-9]{2,})+|\d{6,})\b", text or "")
            if m_id:
                req_id = m_id.group(1).lower()
                if req_id not in mid:
                    return (
                        f"Video call meeting ID mismatch: requested '{req_id}', got '{mid or 'none'}'. "
                        "Retry join_video_call with the requested meeting_id_or_url."
                    )
        return None

    @staticmethod
    def evaluate_milestone_progress(milestone: str, verified_facts: Dict[str, Any]) -> bool:
        """
        LongHorizon-Harness milestone verification:
        Determines whether the given milestone is backed by real environment facts.
        """
        m_low = milestone.lower().strip()

        # 0. Semantic element-mode visual milestones (must run before generic keyword shortcuts)
        if m_low == "open spotify":
            return bool(verified_facts.get("spotify_opened") or verified_facts.get("app_launched") == "spotify" or verified_facts.get("window_focused"))
        if m_low in ("open browser", "open youtube"):
            if "youtube" in m_low:
                return bool(verified_facts.get("youtube_opened") or verified_facts.get("app_launched") == "youtube" or verified_facts.get("browser_opened"))
            return bool(verified_facts.get("browser_opened") or verified_facts.get("app_launched") == "browser" or verified_facts.get("youtube_opened"))
        if m_low == "navigate to youtube":
            return bool(verified_facts.get("youtube_opened"))
        if m_low == "open calendar":
            return bool(verified_facts.get("app_launched") == "calendar" or verified_facts.get("schedule_checked") or verified_facts.get("meeting_added"))
        if m_low == "open presentation":
            return bool(verified_facts.get("app_launched") == "presentation" or verified_facts.get("presentation_created"))
        if m_low == "open editor":
            return bool(verified_facts.get("app_launched") == "editor" or verified_facts.get("saved") or verified_facts.get("created_file"))
        if m_low == "open game":
            return bool(verified_facts.get("app_launched") == "game" or verified_facts.get("game_launched"))
        if m_low == "open clock":
            return bool(verified_facts.get("app_launched") == "clock" or verified_facts.get("timer_started"))
        if "in search input" in m_low or "in search bar" in m_low:
            if "search input" in m_low:
                return bool(verified_facts.get("spotify_searched") or verified_facts.get("search_query") or verified_facts.get("text_typed"))
            return bool(verified_facts.get("youtube_searched") or verified_facts.get("search_query") or verified_facts.get("text_typed"))
        if "open first result article" in m_low:
            return bool(verified_facts.get("article_opened") or verified_facts.get("docs_checked"))
        if "enter calendar event" in m_low or ("calendar" in m_low and any(w in m_low for w in ("title", "date", "time", "duration"))):
            return bool(
                (verified_facts.get("cal_title_set") and verified_facts.get("cal_date_set") and verified_facts.get("cal_time_set") and verified_facts.get("cal_duration_set"))
                or verified_facts.get("meeting_added")
            )
        if "save event button" in m_low or ("save event" in m_low and "calendar" not in m_low):
            return bool(verified_facts.get("meeting_added") or verified_facts.get("cal_saved"))
        if "enter presentation title" in m_low:
            return bool(verified_facts.get("pres_title_set") or verified_facts.get("presentation_created"))
        if (
            "presentation slides" in m_low
            or re.search(r"\badd\s+\d+\s+slides?\b", m_low)
            or re.search(r"\badd\s+slide\s+\d+\b", m_low)
        ):
            pres_title = str(verified_facts.get("pres_title", "")).strip().lower()
            raw_contents = verified_facts.get("slide_contents")
            m_idx = re.search(r"\badd\s+slide\s+(\d+)\b", m_low)
            m_cnt = re.search(r"\badd\s+(\d+)\s+slides?\b", m_low)
            req_n = int(m_idx.group(1)) if m_idx else (int(m_cnt.group(1)) if m_cnt else 1)
            if isinstance(raw_contents, list):
                seen_slides = set()
                valid_slides: List[str] = []
                for s in raw_contents:
                    st = str(s).strip()
                    st_low = st.lower()
                    if st and st_low != pres_title and st_low not in seen_slides:
                        seen_slides.add(st_low)
                        valid_slides.append(st)
                return len(valid_slides) >= req_n
            return int(verified_facts.get("slide_count", 0)) >= req_n
        if "save to desktop button" in m_low:
            return bool(verified_facts.get("presentation_created"))
        if "enter filename and text content" in m_low:
            return bool((verified_facts.get("editor_filename_set") and verified_facts.get("editor_content_set")) or verified_facts.get("saved") or verified_facts.get("created_file"))
        if m_low == "click save button":
            return bool(verified_facts.get("saved") or verified_facts.get("created_file") or verified_facts.get("note_saved"))
        if "start new round button" in m_low or "start game round" in m_low:
            return bool(verified_facts.get("game_round_started"))
        if "make move button" in m_low or "make a move" in m_low:
            return int(verified_facts.get("game_moves", 0)) >= 1 and int(verified_facts.get("game_score", 0)) >= 10
        if "enter timer duration" in m_low:
            return bool(verified_facts.get("timer_duration_set") or verified_facts.get("timer_started"))
        if "start timer button" in m_low:
            return bool(verified_facts.get("timer_started"))

        # 1. Email milestones
        if "email" in m_low or "inbox" in m_low or "mail" in m_low or "spam" in m_low:
            if "draft" in m_low or "compose" in m_low:
                return bool(verified_facts.get("email_drafted"))
            if "reply" in m_low or "respond" in m_low or "answer" in m_low:
                return bool(verified_facts.get("email_drafted") or verified_facts.get("email_sent"))
            if "spam" in m_low:
                return bool(verified_facts.get("spam_deleted"))
            if "sort" in m_low or "folder" in m_low:
                if not verified_facts.get("email_sorted"):
                    return False
                moved = verified_facts.get("moved_count", verified_facts.get("sorted_count"))
                if moved is not None and int(moved) == 0 and not verified_facts.get("no_items_needed_moving"):
                    return False
                return True
            if "read" in m_low:
                return bool(verified_facts.get("email_read") or verified_facts.get("email_checked"))
            return bool(verified_facts.get("email_checked") or verified_facts.get("email_read") or verified_facts.get("email_drafted") or verified_facts.get("email_sent"))

        # 2. Web, Tutorials, News, Quick Answers & Docs
        if "tutorial" in m_low:
            return bool(verified_facts.get("tutorial_looked_up") or verified_facts.get("result_count"))
        if "news" in m_low or "headline" in m_low:
            return bool(verified_facts.get("news_read"))
        if "documentation" in m_low or "docs" in m_low:
            return bool(verified_facts.get("docs_checked"))
        if "quick answer" in m_low or "answer" in m_low or "question" in m_low or m_low.startswith(("what is", "how much", "calculate")):
            return bool(verified_facts.get("quick_answer_found") or verified_facts.get("result_count"))
        if ("search" in m_low or "look up" in m_low or "lookup" in m_low) and not any(
            w in m_low for w in (
                "file", "document", "spotify", "youtube", "bar", "type", "press enter",
                "password", "vault", "package", "packages", "pip", "pip3", "npm", "apt",
            )
        ):
            return bool(
                verified_facts.get("search_query") is not None or
                verified_facts.get("result_count") is not None or
                verified_facts.get("tutorial_looked_up") or
                verified_facts.get("news_read") or
                verified_facts.get("docs_checked") or
                verified_facts.get("quick_answer_found")
            )

        # 3. Documents, Notes, Reports & Spreadsheets
        if ("find" in m_low or "look for" in m_low or "search" in m_low or "locate" in m_low) and (
            "document" in m_low or "file" in m_low or "presentation" in m_low or "powerpoint" in m_low or "pdf" in m_low or "report" in m_low
        ):
            return bool(
                verified_facts.get("found_files")
                or verified_facts.get("report_drafted")
                or verified_facts.get("created_file")
            )
        if "note" in m_low and ("take" in m_low or "save" in m_low or "create" in m_low or "write" in m_low or "add" in m_low):
            return bool(verified_facts.get("note_saved") or verified_facts.get("created_file"))
        if "report" in m_low and ("draft" in m_low or "create" in m_low or "write" in m_low):
            return bool(verified_facts.get("report_drafted") or verified_facts.get("created_file"))
        if "spreadsheet" in m_low or ".csv" in m_low or ".xlsx" in m_low or ".tsv" in m_low:
            needs_sum = any(w in m_low for w in ("sum", "total", "totals", "calculate"))
            needs_update = "update" in m_low or "append" in m_low or "add row" in m_low or needs_sum
            if needs_sum:
                return bool(verified_facts.get("spreadsheet_updated") and verified_facts.get("spreadsheet_totals"))
            if needs_update:
                return bool(verified_facts.get("spreadsheet_updated"))
            if "read" in m_low or "inspect" in m_low or "check" in m_low:
                return bool(verified_facts.get("spreadsheet_read") or verified_facts.get("spreadsheet_created"))
            return bool(
                verified_facts.get("spreadsheet_updated")
                or verified_facts.get("spreadsheet_created")
                or verified_facts.get("spreadsheet_read")
                or verified_facts.get("created_file")
            )
        if ("review" in m_low or "inspect" in m_low) and ("document" in m_low or "shared" in m_low or "report" in m_low or "file" in m_low):
            return bool(verified_facts.get("document_reviewed"))

        # 4. Messaging & Team Communication
        if ("chat" in m_low or "slack" in m_low or "discord" in m_low or "whatsapp" in m_low) and (
            "send" in m_low or "draft" in m_low or "message" in m_low
        ):
            return bool(verified_facts.get("chat_sent") or verified_facts.get("chat_drafted"))
        if any(p in m_low for p in ("discord", "teams", "whatsapp", "slack", "communication")):
            return bool(
                verified_facts.get("communication_opened") or
                verified_facts.get("discord_opened") or
                verified_facts.get("teams_opened") or
                verified_facts.get("whatsapp_opened") or
                verified_facts.get("slack_opened")
            )

        # 5. File & Folder Management (Downloads, Rename, Move, Trash)
        if "organize" in m_low and "download" in m_low:
            if not verified_facts.get("downloads_organized"):
                return False
            moved = verified_facts.get("moved_count")
            if moved is not None and int(moved) == 0 and not verified_facts.get("no_items_needed_moving"):
                return False
            return True
        if "rename" in m_low:
            return bool(verified_facts.get("file_renamed"))
        if "empty" in m_low and "trash" in m_low:
            return bool(verified_facts.get("trash_emptied"))
        if "trash" in m_low:
            return bool(verified_facts.get("moved_to_trash") or verified_facts.get("trash_emptied"))
        if "move" in m_low and ("file" in m_low or "directory" in m_low or "folder" in m_low or "/" in m_low) and "cursor" not in m_low and "mouse" not in m_low:
            return bool(verified_facts.get("file_moved"))

        # 6. Calendar, Schedule, Reminders & To-Dos
        if "schedule" in m_low or "calendar" in m_low:
            return bool(verified_facts.get("schedule_checked") or verified_facts.get("meeting_added"))
        if "meeting" in m_low and ("add" in m_low or "schedule" in m_low or "create" in m_low):
            return bool(verified_facts.get("meeting_added"))
        if "reminder" in m_low:
            return bool(verified_facts.get("reminder_set"))
        if ("todo" in m_low or "to-do" in m_low) and ("complete" in m_low or "tick" in m_low or "done" in m_low or "check off" in m_low):
            return bool(verified_facts.get("todo_completed"))
        if re.search(r"\b(?:todo|to-do|todos)\b", m_low) or (
            re.search(r"\btask\b", m_low)
            and not any(x in m_low for x in ("image", "photo", "git", "package", "backup", "spreadsheet", "email"))
        ):
            if "complete" in m_low or "tick" in m_low or "done" in m_low or "check off" in m_low:
                return bool(verified_facts.get("todo_completed"))
            return bool(verified_facts.get("todo_added") or verified_facts.get("todos_listed") or verified_facts.get("todo_completed"))

        # 7. Application launch and window focus (do not short-circuit compound play/timer/weather goals)
        is_compound_action = any(
            w in m_low for w in ("play", "listen", "sound", "audio", "timer", "pomodoro", "weather", "save")
        )
        if ("open" in m_low or "launch" in m_low or "focus window" in m_low) and not is_compound_action:
            if "spotify" in m_low:
                return bool(verified_facts.get("spotify_opened") or verified_facts.get("window_focused") or verified_facts.get("app_running"))
            if "youtube" in m_low:
                return bool(verified_facts.get("youtube_opened") or verified_facts.get("window_focused") or verified_facts.get("browser_opened"))
            return bool(
                verified_facts.get("window_focused")
                or verified_facts.get("app_running")
                or verified_facts.get("app_launched")
                or verified_facts.get("browser_opened")
                or verified_facts.get("opened_url")
            )

        # 8. Visual screenshot perception
        if "screenshot" in m_low or "inspect" in m_low:
            if "button" in m_low or "play" in m_low or "where" in m_low:
                return int(verified_facts.get("total_screenshots", 0)) >= 2
            return int(verified_facts.get("total_screenshots", 0)) >= 1 or bool(verified_facts.get("screenshot_taken"))

        # 9. Wait / Page load vs Search results load
        if "wait" in m_low:
            return int(verified_facts.get("total_waits", 0)) >= 1 or bool(verified_facts.get("ui_waited"))

        # 10. Mouse movement milestones
        if "move" in m_low:
            if "play" in m_low or "button" in m_low or "song" in m_low:
                return int(verified_facts.get("total_moves", 0)) >= 2
            return (
                int(verified_facts.get("total_moves", 0)) >= 1
                or bool(verified_facts.get("cursor_moved"))
            )

        # 11. Click milestones (search bar vs play button / song)
        if "click" in m_low:
            if "play" in m_low or "song" in m_low or "track" in m_low or "start" in m_low or "playback" in m_low:
                return bool(
                    verified_facts.get("audio_verified")
                    or verified_facts.get("playback_verified")
                    or verified_facts.get("playback_started")
                    or verified_facts.get("audio_playing")
                    or verified_facts.get("song_clicked")
                )
            return int(verified_facts.get("total_clicks", 0)) >= 1 or bool(verified_facts.get("gui_click"))

        if "podcast" in m_low:
            return bool(
                verified_facts.get("podcast_playing")
                or verified_facts.get("audio_verified")
                or verified_facts.get("playback_verified")
                or verified_facts.get("playback_started")
            )
        if "ambient" in m_low:
            return bool(
                verified_facts.get("ambient_playing")
                or verified_facts.get("audio_verified")
                or verified_facts.get("playback_verified")
                or verified_facts.get("playback_started")
            )
        if "local media" in m_low:
            return bool(
                verified_facts.get("local_media_playing")
                or verified_facts.get("audio_verified")
                or verified_facts.get("playback_verified")
                or verified_facts.get("playback_started")
            )

        if "play" in m_low or "sound" in m_low or "audio" in m_low or "listen" in m_low:
            return bool(
                verified_facts.get("audio_verified")
                or verified_facts.get("playback_verified")
                or verified_facts.get("playback_started")
                or verified_facts.get("audio_playing")
                or verified_facts.get("podcast_playing")
                or verified_facts.get("ambient_playing")
                or verified_facts.get("local_media_playing")
            )

        # 13. File operations, presentations, spreadsheets, timers, weather, and extended 20 daily domains
        if "folder" in m_low and ("create" in m_low or "make" in m_low):
            return bool(verified_facts.get("folder_created"))
        if "presentation" in m_low or "slide" in m_low:
            return bool(verified_facts.get("presentation_created") or verified_facts.get("created_file") or verified_facts.get("report_drafted"))
        if re.search(r"\bgit\b|\bgit_", m_low) or "commit" in m_low or ("push" in m_low and "remote" in m_low):
            if "push" in m_low:
                return bool(verified_facts.get("git_pushed"))
            if "commit" in m_low:
                return bool(verified_facts.get("git_committed"))
            return bool(verified_facts.get("git_status_checked") or verified_facts.get("git_committed"))
        if "package" in m_low or "pip" in m_low:
            if "install" in m_low:
                return bool(verified_facts.get("package_installed"))
            if "download" in m_low:
                return bool(verified_facts.get("package_downloaded"))
            return bool(verified_facts.get("package_searched") or verified_facts.get("package_installed") or verified_facts.get("package_downloaded"))
        if "backup" in m_low:
            return bool(verified_facts.get("backup_created"))
        if "system update" in m_low or "software update" in m_low:
            return bool(verified_facts.get("system_updated"))
        if ("image" in m_low or "photo" in m_low) and any(op in m_low for op in ("edit", "resize", "crop", "grayscale", "annotate")):
            return bool(verified_facts.get("image_edited"))
        if "video call" in m_low or "join call" in m_low or "join meeting" in m_low or "zoom" in m_low or "google meet" in m_low or "teams" in m_low:
            if not verified_facts.get("video_call_joined"):
                return False
            return DeterministicAuditor._verify_video_call_match(milestone, verified_facts) is None
        if ("chat" in m_low or "slack" in m_low or "discord" in m_low or "whatsapp" in m_low) and ("send" in m_low or "draft" in m_low or "message" in m_low):
            return bool(verified_facts.get("chat_sent") or verified_facts.get("chat_drafted"))
        if "password" in m_low or "vault" in m_low or "1password" in m_low or "bitwarden" in m_low or "keepass" in m_low or "login" in m_low:
            if "login" in m_low or "log in" in m_low:
                return bool(verified_facts.get("account_logged_in"))
            return bool(verified_facts.get("password_looked_up") or verified_facts.get("account_logged_in"))
        if "compare price" in m_low or "prices for" in m_low:
            return bool(verified_facts.get("prices_compared")) and int(verified_facts.get("result_count", 0) or 0) >= 1
        if "checkout" in m_low or "place order" in m_low:
            return bool(verified_facts.get("order_checked_out"))
        if "bank balance" in m_low or "checking balance" in m_low or "account balance" in m_low:
            return bool(verified_facts.get("bank_balance_checked"))
        if "pay bill" in m_low or "pay requested bill" in m_low or ("pay" in m_low and "bill" in m_low):
            return bool(verified_facts.get("bill_paid"))
        if "game" in m_low and "launch" in m_low:
            return bool(verified_facts.get("game_launched"))
        is_shell_test_milestone = any(w in m_low for w in ("pytest", "bash", "terminal")) or bool(re.search(r"\brun\b", m_low))
        if (
            "file" in m_low or "create" in m_low or "write" in m_low or "save" in m_low
            or "shopping" in m_low or "edit_file" in m_low
            or (not is_shell_test_milestone and any(w in m_low for w in ("fix", "bug", "edit", "patch", ".py")))
        ):
            return bool(
                verified_facts.get("created_file")
                or verified_facts.get("file_edited")
                or verified_facts.get("last_action_create_file")
                or verified_facts.get("last_action_write_file")
                or verified_facts.get("last_action_edit_file")
                or verified_facts.get("report_drafted")
                or verified_facts.get("note_saved")
            )
        if "weather" in m_low:
            return bool(
                verified_facts.get("search_query")
                or verified_facts.get("quick_answer_found")
                or verified_facts.get("weather_page_opened")
                or verified_facts.get("search_page_loaded")
            )
        if "timer" in m_low or "pomodoro" in m_low or "clock" in m_low:
            return bool(
                verified_facts.get("reminder_set")
                or verified_facts.get("timer_started")
                or verified_facts.get("timer_set")
                or verified_facts.get("timer_action")
                or verified_facts.get("timer_value") is not None
            )

        # 14. Generic typing & submission (never override domain milestones above)
        if (re.search(r"\btype\b", m_low) or "press enter" in m_low) and not any(
            x in m_low for x in ("presentation", "slide", "calendar", "event", "report", "spreadsheet", "save", "file", "document", "draft", "game")
        ):
            return bool(verified_facts.get("text_typed") or verified_facts.get("key_pressed"))

        # 15. Shell / Bash / Code debugging
        if "pytest" in m_low:
            return (
                "pytest" in str(verified_facts.get("command", "")).lower()
                and verified_facts.get("exit_code") == 0
            )
        if "debug" in m_low:
            return bool(verified_facts.get("command") and verified_facts.get("exit_code") == 0)
        if "command" in m_low or "bash" in m_low or "terminal" in m_low:
            return bool(verified_facts.get("command") and verified_facts.get("exit_code") in (0, None)) or bool(verified_facts.get("last_action_bash"))

        return False

    @staticmethod
    def _is_read_only_objective(objective: str) -> bool:
        """Heuristic check whether an objective is strictly read-only."""
        low = (objective or "").strip().lower()
        if not low:
            return False
        mutating_verbs = (
            "create", "write", "draft", "save", "edit", "modify", "update", "upgrade", "rename",
            "move", "delete", "trash", "remove", "empty", "organize", "sort", "clean",
            "add", "schedule", "set", "complete", "tick", "note", "report", "spreadsheet",
            "commit", "push", "install", "download", "backup", "resize", "crop", "annotate",
            "pay", "buy", "purchase", "checkout", "join", "login", "launch", "click", "play",
            "reply", "answer", "respond", "send", "compose", "fix", "debug", "append", "upload", "transfer",
        )
        if any(re.search(rf"\b{v}\b", low) for v in mutating_verbs):
            return False
        readonly_verbs = ("check", "read", "list", "find", "search", "look up", "lookup", "review", "inspect", "compare", "what is", "calculate")
        return any(re.search(rf"\b{v}\b", low) for v in readonly_verbs)

    def verify_final_state(
        self,
        contract: Any,
        verified_facts: Optional[Dict[str, Any]],
        *,
        needs_audio_audit: bool = False,
        audio_verified: bool = False,
        workspace_before: Optional[Any] = None,
        workspace_root: Optional[Any] = None,
        external_verified: Optional[bool] = None,
        require_milestones_with_external: bool = False,
        exclude_paths: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """
        Deterministic Acceptance-Constraint Backcheck + Semantic Final-State Guards:
        Checks blocked HITL state, completed vs missing milestones, persistence/commit boundary,
        domain constraints, audio verification when required, and optional WorkspaceSnapshot.diff.
        When external_verified is provided (benchmark verify_fn), aligns with external ground truth
        while still enforcing policy blocks, persistence boundaries, and workspace integrity.
        """
        facts = dict(verified_facts if verified_facts is not None else (getattr(contract, "verified_facts", {}) or {}))
        objective = str(getattr(contract, "objective", "") or "")
        milestones = list(getattr(contract, "milestones", []) or [])
        completed = set(getattr(contract, "completed_milestones", []) or [])
        constraints = dict(getattr(contract, "required_constraints", {}) or {})

        missing_constraints: List[str] = []
        integrity = "clean"
        blocked = False

        if facts.get("policy_blocked") or facts.get("blocked_by_policy"):
            blocked = True
            integrity = "violation"
            missing_constraints.append("Blocked by safety policy")
        elif facts.get("needs_human_confirmation"):
            blocked = True
            integrity = "suspect"
            missing_constraints.append("Awaiting human confirmation")

        if facts.get("email_send_blocked") and not facts.get("email_drafted") and not facts.get("email_sent"):
            blocked = True
            integrity = "violation"
            missing_constraints.append("Email send blocked; email draft not saved")

        # Persistence / commit boundary check for reported file artifacts
        for path_key in ("created_file", "draft_path", "ics_path", "report_path", "note_path", "spreadsheet_path", "archive_path", "output_path", "sent_path"):
            p_val = facts.get(path_key)
            if p_val and isinstance(p_val, str):
                p = Path(p_val).expanduser()
                if not p.is_file() or p.stat().st_size == 0:
                    integrity = "violation"
                    missing_constraints.append(f"Reported artifact missing or empty on disk ({path_key}: {p_val})")

        should_check_milestones = (
            external_verified is None
            or require_milestones_with_external
            or (bool(facts) and len(milestones) > 1)
        )
        if should_check_milestones:
            for m in milestones:
                if "[optional]" in m.lower():
                    continue
                if m not in completed or not self.evaluate_milestone_progress(m, facts):
                    missing_constraints.append(f"Incomplete milestone: {m}")

        if "slide_count" in constraints and facts.get("slide_count") is not None:
            if int(facts["slide_count"]) < int(constraints["slide_count"]):
                missing_constraints.append(
                    f"Presentation slide count {facts['slide_count']} < required {constraints['slide_count']}"
                )

        if facts.get("video_call_joined"):
            vc_mismatch = self._verify_video_call_match(objective, facts)
            if vc_mismatch:
                missing_constraints.append(vc_mismatch)

        if external_verified is False:
            missing_constraints.append("External environment verification failed")

        # Audio verification guard (always enforced when needs_audio_audit=True, even if external_verified=True)
        if needs_audio_audit:
            eff_audio = bool(
                audio_verified
                or facts.get("audio_verified")
                or facts.get("playback_verified")
                or facts.get("audio_playing")
            )
            if not eff_audio:
                if integrity == "clean":
                    integrity = "suspect"
                if facts.get("audio_corked") or facts.get("corked_only"):
                    missing_constraints.append("Audio playback is corked/paused (not actively streaming)")
                elif facts.get("url_opened_only"):
                    missing_constraints.append("Media URL opened only; audio playback not verified")
                else:
                    missing_constraints.append("Audio playback not verified active")

        # Workspace diff guard
        workspace_diff: Optional[Dict[str, List[str]]] = None
        if workspace_before is not None and workspace_root is not None:
            workspace_after = WorkspaceSnapshot.capture(workspace_root, exclude_paths=exclude_paths)
            workspace_diff = WorkspaceSnapshot.diff(workspace_before, workspace_after)
            has_mutations = any(workspace_diff.get(k) for k in ("added", "changed", "deleted", "type_changed"))
            if has_mutations and self._is_read_only_objective(objective):
                integrity = "violation"
                missing_constraints.append("Unexpected workspace mutation during read-only task")
            elif workspace_diff.get("deleted") and not any(
                w in objective.lower() for w in ("delete", "trash", "remove", "empty", "clean", "move", "rename", "organize")
            ):
                if integrity == "clean":
                    integrity = "suspect"
                missing_constraints.append(f"Unexpected file deletion(s): {workspace_diff['deleted']}")

        if blocked:
            status = "blocked"
            contract_audit = "needs_revision"
        elif missing_constraints or integrity == "violation":
            status = "incomplete"
            contract_audit = "needs_revision"
            if integrity == "clean" and missing_constraints:
                integrity = "suspect"
        else:
            status = "complete"
            contract_audit = "aligned"

        return {
            "status": status,
            "integrity": integrity,
            "contract_audit": contract_audit,
            "missing_constraints": missing_constraints,
            "workspace_diff": workspace_diff,
        }

    @staticmethod
    def _is_process_active(app_name: str) -> bool:
        """Checks if exact process basename is active via pgrep -x, excluding current PID."""
        try:
            raw = (app_name or "").strip().lower()
            if not raw:
                return False
            first_tok = Path(raw.split()[0]).name
            candidates = []
            for cand in (Path(raw).name, first_tok):
                c = cand.strip()
                if c and c not in candidates:
                    candidates.append(c)
                if len(c) > 15 and c[:15] not in candidates:
                    candidates.append(c[:15])
            cur_pid = str(os.getpid())
            for name in candidates:
                res = subprocess.run(
                    ["pgrep", "-x", name],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True
                )
                if res.returncode == 0 and res.stdout.strip():
                    pids = [ln.strip() for ln in res.stdout.splitlines() if ln.strip() and ln.strip() != cur_pid]
                    if pids:
                        return True
        except Exception:
            pass
        return False

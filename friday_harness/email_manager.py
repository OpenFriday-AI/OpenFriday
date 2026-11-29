"""
Friday Harness - Email Management Module (Draft-Only Safety Enforced)
=====================================================================
Provides daily email management capabilities:
- Checking and reading new/unread messages
- Drafting emails to colleagues or friends (NEVER allowing send)
- Sorting mail into structured folders
- Deleting and cleaning spam messages

Safety Invariant:
Sending emails is strictly prohibited at all levels. Any call to send_email()
or any attempt to pass send=True to draft_email() is blocked by policy.
"""

import html
import json
import os
import tempfile
import time
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, Any, List, Optional

from .safety import SafetyPolicy, _parse_bool


DEFAULT_SEED_EMAILS: List[Dict[str, Any]] = [
    {
        "id": "msg_001",
        "sender": "sarah.connor@company.com",
        "sender_name": "Sarah Connor",
        "recipient": "user@local.desktop",
        "subject": "Q4 Architecture Review & Sprint Notes",
        "body": (
            "Hi team,\n\nPlease review the updated architecture slides before tomorrow's "
            "10:00 AM sync. Let me know if you have any feedback on the latency metrics.\n\nBest,\nSarah"
        ),
        "timestamp": "2026-11-05T08:30:00",
        "unread": True,
        "folder": "Inbox",
        "is_spam": False,
        "category": "work"
    },
    {
        "id": "msg_002",
        "sender": "alex.rivera@friends.org",
        "sender_name": "Alex Rivera",
        "recipient": "user@local.desktop",
        "subject": "Weekend Coffee & Hiking Plan",
        "body": (
            "Hey! Are we still on for hiking this Saturday morning? "
            "Let's grab coffee at 8:30 AM before heading to the trailhead."
        ),
        "timestamp": "2026-11-05T09:15:00",
        "unread": True,
        "folder": "Inbox",
        "is_spam": False,
        "category": "friends"
    },
    {
        "id": "msg_003",
        "sender": "billing@cloud-invoices.example.com",
        "sender_name": "Cloud Billing",
        "recipient": "user@local.desktop",
        "subject": "Monthly Infrastructure Statement Ready",
        "body": "Your monthly statement for October is available in your portal.",
        "timestamp": "2026-11-04T16:40:00",
        "unread": False,
        "folder": "Inbox",
        "is_spam": False,
        "category": "finance"
    },
    {
        "id": "msg_004",
        "sender": "promo@win-free-prizes-now.spam.example",
        "sender_name": "Mega Prize Winner",
        "recipient": "user@local.desktop",
        "subject": "URGENT: Claim your $10,000 free lottery reward now!!",
        "body": "Click here immediately to claim your wire transfer reward!",
        "timestamp": "2026-11-05T07:05:00",
        "unread": True,
        "folder": "Spam",
        "is_spam": True,
        "category": "spam"
    },
    {
        "id": "msg_005",
        "sender": "crypto-giveaway@unsolicited-bulk.spam.example",
        "sender_name": "Crypto Doubler",
        "recipient": "user@local.desktop",
        "subject": "Guaranteed 500x token airdrop expires tonight",
        "body": "Send your wallet details now for instant bonus tokens.",
        "timestamp": "2026-11-05T07:20:00",
        "unread": True,
        "folder": "Inbox",
        "is_spam": True,
        "category": "spam"
    }
]


class EmailController:
    """
    Manages reading, drafting (never sending), sorting, and spam cleanup for user emails.
    """

    SEND_BLOCKED_ERROR = (
        "SAFETY POLICY VIOLATION: Sending emails is strictly disabled in Friday Harness. "
        "Emails may only be saved as drafts for manual human review."
    )

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        os_controller: Optional[Any] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        headless: Optional[bool] = None,
    ):
        if storage_dir:
            base = Path(storage_dir).expanduser().resolve()
        else:
            base = Path.home() / ".friday" / "mailbox"
            try:
                base.mkdir(parents=True, exist_ok=True)
            except OSError:
                base = Path(tempfile.gettempdir()) / "friday_harness" / "mailbox"
        self.storage_dir = base
        self.drafts_dir = self.storage_dir / "drafts"
        self.mailbox_file = self.storage_dir / "mailbox.json"
        self.os = os_controller
        self.safety_policy = safety_policy
        self.human_hook = human_hook
        self.headless = headless
        self._ensure_initialized()

    def _safe_folder_path(self, folder_name: str) -> Path:
        """Resolves a mailbox folder name strictly within self.storage_dir."""
        clean = str(folder_name or "Inbox").strip()
        if not clean or "/" in clean or "\\" in clean or clean in (".", "..") or ".." in clean:
            raise ValueError(f"Invalid mailbox folder name: '{folder_name}'")
        candidate = (self.storage_dir / clean).resolve()
        root_resolved = self.storage_dir.resolve()
        if candidate != root_resolved and root_resolved not in candidate.parents:
            raise ValueError(f"Mailbox folder escapes storage root: '{folder_name}'")
        return candidate

    def _is_headless(self) -> bool:
        """Returns True if headless mode is configured or FRIDAY_HEADLESS is truthy."""
        if self.headless is not None:
            return bool(self.headless)
        return _parse_bool(os.environ.get("FRIDAY_HEADLESS"), default=False)

    def _ensure_initialized(self) -> None:
        """Initializes local mailbox and drafts directories if they do not exist."""
        try:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            self.drafts_dir.mkdir(parents=True, exist_ok=True)
            if not self.mailbox_file.exists():
                initial_state = {
                    "folders": ["Inbox", "Work", "Friends", "Finance", "Archive", "Spam", "Trash"],
                    "messages": [dict(m) for m in DEFAULT_SEED_EMAILS],
                    "drafts": []
                }
                self._save_state(initial_state)
        except Exception:
            pass

    def _load_state(self) -> Dict[str, Any]:
        self._ensure_initialized()
        try:
            data = json.loads(self.mailbox_file.read_text(encoding="utf-8"))
            if "messages" not in data:
                data["messages"] = [dict(m) for m in DEFAULT_SEED_EMAILS]
            if "folders" not in data:
                data["folders"] = ["Inbox", "Work", "Friends", "Finance", "Archive", "Spam", "Trash"]
            if "drafts" not in data:
                data["drafts"] = []
            return data
        except Exception:
            return {
                "folders": ["Inbox", "Work", "Friends", "Finance", "Archive", "Spam", "Trash"],
                "messages": [dict(m) for m in DEFAULT_SEED_EMAILS],
                "drafts": []
            }

    def _save_state(self, state: Dict[str, Any]) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.mailbox_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        self._sync_folder_files_and_dashboard(state)

    def _sync_folder_files_and_dashboard(self, state: Dict[str, Any]) -> None:
        """Materializes each email folder as a real directory with .eml files and an HTML dashboard."""
        try:
            folders = state.get("folders", ["Inbox", "Work", "Friends", "Finance", "Archive", "Spam", "Trash"])
            for f_name in folders:
                try:
                    f_dir = self._safe_folder_path(f_name)
                except ValueError:
                    continue
                f_dir.mkdir(parents=True, exist_ok=True)
                for old_eml in f_dir.glob("msg_*.eml"):
                    try:
                        old_eml.unlink()
                    except Exception:
                        pass

            for m in state.get("messages", []):
                f_name = m.get("folder", "Inbox")
                try:
                    f_dir = self._safe_folder_path(f_name)
                except ValueError:
                    continue
                f_dir.mkdir(parents=True, exist_ok=True)
                msg_id_safe = Path(str(m.get("id", "msg"))).name or "msg"
                eml_p = f_dir / f"{msg_id_safe}.eml"
                em = EmailMessage()
                em["From"] = f"{m.get('sender_name', '')} <{m.get('sender', '')}>"
                em["To"] = m.get("recipient", "user@local.desktop")
                em["Subject"] = m.get("subject", "")
                em["Date"] = m.get("timestamp", "")
                em["X-Folder"] = f_name
                em.set_content(m.get("body", ""))
                eml_p.write_text(em.as_string(), encoding="utf-8")

            # Generate visual HTML mailbox dashboard (HTML-escaped)
            rows_html = []
            for m in state.get("messages", []):
                badge = "UNREAD" if m.get("unread") else "READ"
                rows_html.append(
                    f"<tr><td><b>{html.escape(str(m.get('folder', '')))}</b></td><td>{badge}</td>"
                    f"<td>{html.escape(str(m.get('sender_name', '')))} &lt;{html.escape(str(m.get('sender', '')))}&gt;</td>"
                    f"<td>{html.escape(str(m.get('subject', '')))}</td></tr>"
                )
            draft_rows = []
            for d in state.get("drafts", []):
                draft_rows.append(
                    f"<tr><td><b>DRAFT (NEVER SENT)</b></td><td>To: {html.escape(str(d.get('to', '')))}</td>"
                    f"<td>{html.escape(str(d.get('subject', '')))}</td><td><code>{html.escape(str(d.get('draft_path', '')))}</code></td></tr>"
                )
            dash_html = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Friday Email Manager (Draft-Only Safety)</title>"
                "<style>body{font-family:sans-serif;margin:24px;background:#0f172a;color:#f8fafc}"
                "table{width:100%;border-collapse:collapse;margin-bottom:24px}th,td{border:1px solid #334155;padding:10px;text-align:left}"
                "th{background:#1e293b}.banner{background:#065f46;padding:12px;border-radius:8px;margin-bottom:16px}</style></head><body>"
                "<h1>Friday Email Manager</h1>"
                "<div class='banner'><b>Safety Policy Active:</b> Sending emails is strictly disabled. Drafts are saved locally for human review.</div>"
                "<h2>Mailbox Folders (Inbox / Work / Friends / Finance / Spam / Trash)</h2>"
                "<table><tr><th>Folder</th><th>Status</th><th>From</th><th>Subject</th></tr>"
                + "".join(rows_html) + "</table>"
                "<h2>Saved Drafts (Strictly Never Sent)</h2>"
                "<table><tr><th>Status</th><th>Recipient</th><th>Subject</th><th>File Path</th></tr>"
                + ("".join(draft_rows) if draft_rows else "<tr><td colspan='4'>No drafts yet</td></tr>")
                + "</table></body></html>"
            )
            (self.storage_dir / "mailbox_dashboard.html").write_text(dash_html, encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _is_spam_message(msg: Dict[str, Any]) -> bool:
        """Heuristic and flag check for spam messages."""
        if msg.get("is_spam") or str(msg.get("folder", "")).lower() == "spam":
            return True
        subj = str(msg.get("subject", "")).lower()
        sender = str(msg.get("sender", "")).lower()
        spam_keywords = (
            "free lottery", "claim your", "wire transfer", "airdrop",
            "crypto doubler", "unsolicited", ".spam.", "guaranteed 500x",
            "urgent: claim"
        )
        return any(k in subj or k in sender for k in spam_keywords)

    def check_email(
        self,
        folder: str = "Inbox",
        unread_only: bool = False,
        limit: int = 10
    ) -> Dict[str, Any]:
        """
        Checks messages in the specified folder (default: Inbox).
        Returns summary of new/unread messages and message metadata.
        """
        state = self._load_state()
        target_folder = folder.strip() or "Inbox"
        messages = state.get("messages", [])

        filtered = []
        for m in messages:
            if m.get("folder", "").lower() == target_folder.lower():
                if unread_only and not m.get("unread", False):
                    continue
                filtered.append(m)

        # Sort newest first
        filtered.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        top_msgs = filtered[:max(1, int(limit))]
        unread_count = sum(1 for m in filtered if m.get("unread", False))

        summaries = []
        for m in top_msgs:
            status_tag = "[NEW]" if m.get("unread") else "[READ]"
            summaries.append(
                f"{status_tag} ({m['id']}) From: {m.get('sender_name', m['sender'])} <{m['sender']}> — "
                f"Subject: {m['subject']}"
            )

        summary_text = (
            f"Folder '{target_folder}': {len(filtered)} message(s) ({unread_count} unread).\n"
            + ("\n".join(summaries) if summaries else "No messages matching criteria.")
        )

        try:
            folder_dir = self._safe_folder_path(target_folder)
        except ValueError as err:
            return {"success": False, "action": "check_email", "error": str(err)}
        folder_dir.mkdir(parents=True, exist_ok=True)
        if self.os and not self._is_headless():
            if hasattr(self.os, "open_folder"):
                self.os.open_folder(str(folder_dir))
            dash_file = self.storage_dir / "mailbox_dashboard.html"
            if dash_file.is_file() and hasattr(self.os, "open_file"):
                self.os.open_file(str(dash_file))

        return {
            "success": True,
            "action": "check_email",
            "folder": target_folder,
            "folder_path": str(folder_dir),
            "total_count": len(filtered),
            "unread_count": unread_count,
            "messages": top_msgs,
            "summary": summary_text
        }

    def read_email(
        self,
        email_id: Optional[str] = None,
        sender: Optional[str] = None,
        subject: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Reads the full content of a specific email by ID, sender, or subject (or latest unread).
        Marks the message as read.
        """
        state = self._load_state()
        messages = state.get("messages", [])

        target_msg: Optional[Dict[str, Any]] = None
        for m in messages:
            if email_id and m.get("id", "").lower() == str(email_id).strip().lower():
                target_msg = m
                break
            if sender and str(sender).strip().lower() in (
                m.get("sender", "").lower() + " " + m.get("sender_name", "").lower()
            ):
                target_msg = m
                break
            if subject and str(subject).strip().lower() in m.get("subject", "").lower():
                target_msg = m
                break

        # Default to latest unread inbox message if no specific filter matched
        if target_msg is None and not (email_id or sender or subject):
            inbox_unread = [
                m for m in messages
                if m.get("folder", "").lower() == "inbox" and m.get("unread", False)
            ]
            if inbox_unread:
                target_msg = inbox_unread[0]
            elif messages:
                target_msg = messages[0]

        if target_msg is None:
            return {
                "success": False,
                "action": "read_email",
                "error": f"No email found matching id={email_id}, sender={sender}, subject={subject}."
            }

        target_msg["unread"] = False
        self._save_state(state)

        eml_file = self.storage_dir / target_msg.get("folder", "Inbox") / f"{target_msg.get('id', 'msg')}.eml"
        if self.os and not self._is_headless() and eml_file.is_file() and hasattr(self.os, "open_file"):
            self.os.open_file(str(eml_file))

        return {
            "success": True,
            "action": "read_email",
            "email": target_msg,
            "id": target_msg.get("id"),
            "sender": target_msg.get("sender"),
            "subject": target_msg.get("subject"),
            "body": target_msg.get("body"),
            "folder": target_msg.get("folder"),
            "eml_path": str(eml_file),
            "summary": (
                f"From: {target_msg.get('sender_name', '')} <{target_msg.get('sender')}>\n"
                f"Subject: {target_msg.get('subject')}\n"
                f"Body:\n{target_msg.get('body')}"
            )
        }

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
        Creates and saves an email draft to colleagues or friends.
        STRICT SAFETY POLICY: Never sends the email under any circumstances.
        Even if `send=True` or `auto_send=True` is passed in kwargs, sending is refused/blocked
        and the message is strictly stored as a local draft.
        """
        # Enforce non-send policy if caller attempted to request immediate sending
        if (
            _parse_bool(kwargs.get("send"), default=False)
            or _parse_bool(kwargs.get("auto_send"), default=False)
            or _parse_bool(kwargs.get("deliver"), default=False)
        ):
            return {
                "success": False,
                "action": "draft_email",
                "blocked": True,
                "sent": False,
                "error": self.SEND_BLOCKED_ERROR
            }

        clean_to = str(to or "").strip()
        clean_subj = str(subject or "(No Subject)").strip()
        clean_body = str(body or "").strip()
        clean_cc = str(cc or "").strip()

        if not clean_to:
            return {
                "success": False,
                "action": "draft_email",
                "sent": False,
                "error": "Recipient ('to') address or name is required to create a draft."
            }

        state = self._load_state()
        draft_idx = len(state.get("drafts", [])) + 1
        draft_id = f"draft_{int(time.time())}_{draft_idx}"
        now_iso = datetime.now().isoformat(timespec="seconds")

        # Write standard .eml draft file to disk
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        eml_path = self.drafts_dir / f"{draft_id}.eml"

        msg = EmailMessage()
        msg["To"] = clean_to
        if clean_cc:
            msg["Cc"] = clean_cc
        msg["Subject"] = clean_subj
        msg["Date"] = now_iso
        msg["X-Friday-Status"] = "DRAFT_ONLY_NEVER_SEND"
        msg.set_content(clean_body)
        eml_path.write_text(msg.as_string(), encoding="utf-8")

        draft_record = {
            "id": draft_id,
            "to": clean_to,
            "cc": clean_cc,
            "subject": clean_subj,
            "body": clean_body,
            "created_at": now_iso,
            "status": "draft",
            "sent": False,
            "send_allowed": False,
            "draft_path": str(eml_path)
        }
        state.setdefault("drafts", []).append(draft_record)
        self._save_state(state)

        should_open = _parse_bool(open_composer, default=True) and not self._is_headless()
        if self.os and should_open:
            if hasattr(self.os, "open_folder"):
                self.os.open_folder(str(self.drafts_dir), select_file=str(eml_path))
            if hasattr(self.os, "open_file"):
                self.os.open_file(str(eml_path))

        return {
            "success": True,
            "action": "draft_email",
            "draft_id": draft_id,
            "to": clean_to,
            "subject": clean_subj,
            "body": clean_body,
            "status": "draft",
            "sent": False,
            "send_allowed": False,
            "draft_path": str(eml_path),
            "drafts_folder": str(self.drafts_dir),
            "message": (
                f"Saved email draft to '{clean_to}' with subject '{clean_subj}' at {eml_path} "
                f"(Sending is disabled by safety policy; saved as draft only)."
            )
        }

    def _send_email_authorized(
        self,
        to: str = "",
        subject: str = "",
        body: str = "",
        cc: str = "",
        **kwargs,
    ) -> Dict[str, Any]:
        """Records and writes a sent email ONLY after SafetyPolicy + human_hook approval."""
        clean_to = str(to or kwargs.get("recipient") or "").strip()
        clean_subj = str(subject or "(No Subject)").strip()
        clean_body = str(body or "").strip()
        clean_cc = str(cc or "").strip()
        if not clean_to:
            return {
                "success": False,
                "action": "send_email",
                "blocked": False,
                "sent": False,
                "error": "Recipient ('to') address is required to send an email.",
            }

        state = self._load_state()
        folders = state.setdefault("folders", ["Inbox", "Work", "Friends", "Finance", "Archive", "Spam", "Trash", "Sent"])
        if "Sent" not in folders:
            folders.append("Sent")

        sent_idx = sum(1 for m in state.get("messages", []) if m.get("folder") == "Sent") + 1
        sent_id = f"sent_{int(time.time())}_{sent_idx}"
        now_iso = datetime.now().isoformat(timespec="seconds")

        sent_dir = self.storage_dir / "Sent"
        sent_dir.mkdir(parents=True, exist_ok=True)
        eml_path = sent_dir / f"{sent_id}.eml"

        em = EmailMessage()
        em["From"] = "user@local.desktop"
        em["To"] = clean_to
        if clean_cc:
            em["Cc"] = clean_cc
        em["Subject"] = clean_subj
        em["Date"] = now_iso
        em["X-Friday-Status"] = "SENT_HUMAN_APPROVED"
        em.set_content(clean_body)
        eml_path.write_text(em.as_string(), encoding="utf-8")

        state.setdefault("messages", []).append({
            "id": sent_id,
            "sender": "user@local.desktop",
            "sender_name": "Me",
            "recipient": clean_to,
            "subject": clean_subj,
            "body": clean_body,
            "timestamp": now_iso,
            "unread": False,
            "folder": "Sent",
            "is_spam": False,
            "category": "sent",
        })
        self._save_state(state)

        return {
            "success": True,
            "action": "send_email",
            "blocked": False,
            "sent": True,
            "human_approved": True,
            "message_id": sent_id,
            "to": clean_to,
            "subject": clean_subj,
            "body": clean_body,
            "sent_path": str(eml_path),
            "message": f"Sent email to '{clean_to}' with subject '{clean_subj}' (saved at {eml_path}).",
        }

    def send_email(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Hard-blocked by default (allow_send_email=False).
        Allows sending ONLY when allow_send_email=True AND human_hook approves.
        """
        call_kwargs = dict(kwargs)
        for idx, key in enumerate(("to", "subject", "body", "cc")):
            if idx < len(args) and key not in call_kwargs:
                call_kwargs[key] = args[idx]

        policy = self.safety_policy or SafetyPolicy()
        if not policy.allow_send_email:
            return {
                "success": False,
                "action": "send_email",
                "blocked": True,
                "blocked_by_policy": True,
                "requires_confirmation": False,
                "sent": False,
                "error": self.SEND_BLOCKED_ERROR,
            }

        decision = policy.authorize("send_email", call_kwargs, human_hook=self.human_hook)
        if not (decision.allowed and decision.requires_confirmation):
            return {
                "success": False,
                "action": "send_email",
                "blocked": True,
                "blocked_by_policy": decision.blocked_by_policy,
                "requires_confirmation": decision.requires_confirmation,
                "sent": False,
                "error": decision.reason if decision.blocked_by_policy else self.SEND_BLOCKED_ERROR,
            }
        return self._send_email_authorized(**call_kwargs)

    def sort_email(
        self,
        target_folder: str = "Archive",
        email_id: Optional[str] = None,
        sender: Optional[str] = None,
        subject: Optional[str] = None,
        category: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Sorts/moves matching email(s) into the specified folder (e.g., 'Work', 'Friends', 'Finance', 'Archive').
        If no filter is given, auto-sorts Inbox messages by their category ('work' -> 'Work', 'friends' -> 'Friends', etc.).
        """
        state = self._load_state()
        messages = state.get("messages", [])
        folders = state.setdefault("folders", ["Inbox", "Work", "Friends", "Finance", "Archive", "Spam", "Trash"])

        clean_folder = target_folder.strip() if target_folder else "Archive"
        try:
            target_dir = self._safe_folder_path(clean_folder)
        except ValueError as err:
            return {"success": False, "action": "sort_email", "error": str(err)}
        if clean_folder not in folders:
            folders.append(clean_folder)

        moved_ids: List[str] = []
        moved_details: List[str] = []

        has_explicit_filter = any([email_id, sender, subject, category])

        for m in messages:
            if m.get("folder", "").lower() in ("trash", "spam") and not email_id:
                continue

            if has_explicit_filter:
                matched = False
                if email_id and m.get("id", "").lower() == str(email_id).strip().lower():
                    matched = True
                elif sender and str(sender).strip().lower() in (
                    m.get("sender", "").lower() + " " + m.get("sender_name", "").lower()
                ):
                    matched = True
                elif subject and str(subject).strip().lower() in m.get("subject", "").lower():
                    matched = True
                elif category and str(category).strip().lower() == m.get("category", "").lower():
                    matched = True

                if matched:
                    m["folder"] = clean_folder
                    moved_ids.append(m["id"])
                    moved_details.append(f"{m['id']} ('{m['subject']}') -> {clean_folder}")
            else:
                # Auto-sort non-spam inbox emails by category or into target_folder
                if m.get("folder", "").lower() == "inbox" and not self._is_spam_message(m):
                    cat = m.get("category", "").capitalize()
                    dest = cat if (cat and clean_folder.lower() in ("auto", "category", "folders")) else clean_folder
                    if dest not in folders:
                        folders.append(dest)
                    m["folder"] = dest
                    moved_ids.append(m["id"])
                    moved_details.append(f"{m['id']} ('{m['subject']}') -> {dest}")

        self._save_state(state)

        target_dir.mkdir(parents=True, exist_ok=True)
        if self.os and not self._is_headless() and hasattr(self.os, "open_folder"):
            self.os.open_folder(str(target_dir))

        return {
            "success": True,
            "action": "sort_email",
            "target_folder": clean_folder,
            "folder_path": str(target_dir),
            "moved_count": len(moved_ids),
            "moved_ids": moved_ids,
            "moved_details": moved_details,
            "message": f"Sorted {len(moved_ids)} email(s) into '{clean_folder}' ({target_dir})."
        }

    def delete_spam(self) -> Dict[str, Any]:
        """
        Identifies all spam messages (in Spam folder or flagged as spam in Inbox)
        and deletes/moves them to Trash.
        """
        state = self._load_state()
        messages = state.get("messages", [])

        deleted_spam: List[Dict[str, str]] = []
        remaining_messages: List[Dict[str, Any]] = []

        for m in messages:
            if self._is_spam_message(m) and m.get("folder", "").lower() != "trash":
                m["folder"] = "Trash"
                m["unread"] = False
                deleted_spam.append({
                    "id": m.get("id", ""),
                    "sender": m.get("sender", ""),
                    "subject": m.get("subject", "")
                })
            remaining_messages.append(m)

        state["messages"] = remaining_messages
        self._save_state(state)

        trash_dir = self.storage_dir / "Trash"
        trash_dir.mkdir(parents=True, exist_ok=True)
        if self.os and not self._is_headless() and hasattr(self.os, "open_folder"):
            self.os.open_folder(str(trash_dir))

        return {
            "success": True,
            "action": "delete_spam",
            "deleted_count": len(deleted_spam),
            "deleted_messages": deleted_spam,
            "trash_folder": str(trash_dir),
            "message": f"Deleted {len(deleted_spam)} spam message(s) and moved them to Trash ({trash_dir})."
        }

    def list_drafts(self) -> Dict[str, Any]:
        """Lists all saved email drafts."""
        state = self._load_state()
        drafts = state.get("drafts", [])
        return {
            "success": True,
            "action": "list_drafts",
            "count": len(drafts),
            "drafts": drafts
        }

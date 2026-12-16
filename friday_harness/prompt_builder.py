"""
Friday Harness - Hermes-Inspired Tiered Prompt Builder
======================================================
Implements a 3-tier prompt architecture adapted from NousResearch/hermes-agent:
- Stable Tier: Invariant identity, XML tool schema, <think> instructions. Cachable in llama.cpp / Vulkan.
- Context Tier: Live desktop environment snapshot (OS, resolution, user, active window).
- Volatile Tier: Active task objective, verified facts from MEA auditor, and tool observations.
"""

import getpass
import platform
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .prompt import FRIDAY_CORE
from .role_prompts import assistant_history, assistant_prefix, load_role_prompt


@dataclass
class EnvironmentSnapshot:
    """Live desktop environment context."""
    os_name: str = field(default_factory=platform.system)
    username: str = field(default_factory=getpass.getuser)
    home_dir: str = field(default_factory=lambda: str(Path.home()))
    work_dir: str = field(default_factory=lambda: str(Path.home() / "Desktop"))
    screen_width: int = 1024
    screen_height: int = 576
    active_window: str = "Desktop"


_DOMAIN_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("email", ("email", "inbox", "mail", "spam", "draft an email")),
    ("video_call", ("video call", "zoom", "google meet", "join call", "join meeting", "webex", "jitsi")),
    ("messaging", ("discord", "slack", "whatsapp", "teams", "chat message", "send message")),
    ("passwords", ("password", "1password", "bitwarden", "keepass", "vault", "login", "sign in", "credentials")),
    ("banking", ("bank", "balance", "pay bill", "bill payment", "transfer money", "checking account")),
    ("shopping", ("compare prices", "price", "checkout", "buy ", "place order", "shopping cart", "amazon")),
    ("git", ("git ", "git_", "commit", "push", "repository", "repo")),
    ("packages", ("package", "pip ", "pip3", "apt ", "npm ", "cargo ")),
    ("backup_update", ("backup", "archive", "system update", "apt upgrade", "software update")),
    ("media_edit", ("edit image", "resize image", "crop image", "grayscale", "annotate image", "photo", ".png", ".jpg")),
    ("code", ("pytest", ".py", "script", "code ", "run command", "bash", "terminal", "python")),
    ("presentation", ("presentation", "slides", "slide deck", "powerpoint", "pptx", "impress")),
    ("spreadsheet", ("spreadsheet", "budget", ".csv", ".tsv", ".xlsx", "excel", "calc")),
    ("calendar", ("calendar", "schedule", "meeting", "reminder", "todo", "to-do", "timer", "pomodoro", "alarm")),
    ("files", ("downloads", "rename", "move file", "trash", "folder", "directory", "organize")),
    ("document", ("note", "report", "document", "pdf", "shopping list", "text editor", "save it as")),
    ("media", ("spotify", "youtube", "podcast", "ambient", "local media", "music", "play ")),
    ("game", ("game", "steam", "launch game", "minecraft", "retroarch")),
    ("browser", ("browser", "search", "weather", "tutorial", "news", "documentation", "docs", "what is", "calculate")),
    ("gui", ("screenshot", "take a screenshot", "click", "double click", "right click", "move cursor", "move mouse", "hotkey", "press key", "focus window", "open app", "type text")),
)

_HITL_DOMAIN_TRIGGERS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("send_email", ("send email", "send an email")),
    ("git_push", ("git push", "push to remote", "push commits")),
    ("install_package", ("install package", "pip install", "install ")),
    ("run_system_update", ("system update", "os update", "upgrade system", "apt upgrade")),
    ("join_video_call", ("join call", "join meeting", "video call")),
    ("send_chat_message", ("send chat", "send message", "message on slack", "message on discord")),
    ("login_account", ("login", "log in", "sign in")),
    ("checkout_order", ("checkout", "place order", "buy now", "purchase")),
    ("pay_bill", ("pay bill", "submit payment", "pay the bill", "transfer")),
    ("empty_trash", ("empty trash", "clear trash")),
)


@dataclass
class TaskContract:
    """Manage-Execute-Audit task state contract adapted from LongHorizon-Harness."""
    objective: str
    milestones: List[str] = field(default_factory=list)
    current_milestone_idx: int = 0
    completed_milestones: List[str] = field(default_factory=list)
    current_subtask: str = ""
    acceptance_criteria: str = ""
    verified_facts: Dict[str, Any] = field(default_factory=dict)
    missing_inputs: List[str] = field(default_factory=list)
    last_audit_note: Optional[str] = None
    domain: str = "general"
    domains: List[str] = field(default_factory=list)
    required_constraints: Dict[str, Any] = field(default_factory=dict)
    requires_audio_verification: bool = False
    requires_hitl_for: List[str] = field(default_factory=list)
    grounding_mode: str = "coordinates"

    def __post_init__(self):
        analyzed = self._analyze_objective(self.objective)
        if self.domain == "general":
            self.domain = analyzed["domain"]
        if not self.domains:
            detected = list(analyzed.get("domains") or [self.domain])
            if self.domain != "general" and self.domain not in detected:
                self.domains = [self.domain] + [d for d in detected if d != "general"]
            else:
                self.domains = detected
        if not self.required_constraints:
            self.required_constraints = analyzed["required_constraints"]
        if not self.requires_audio_verification:
            self.requires_audio_verification = analyzed["requires_audio_verification"]
        if not self.requires_hitl_for:
            self.requires_hitl_for = analyzed["requires_hitl_for"]
        if not self.milestones and self.objective:
            self.milestones = self.decompose_goal(self.objective, grounding_mode=self.grounding_mode)
        if not self.current_subtask:
            self.update_subtask()
        else:
            self.missing_inputs = self.extract_missing_inputs(self.current_subtask)

    @classmethod
    def detect_domains(cls, goal: str) -> List[str]:
        """Returns all domains matched by goal keywords in priority order (or ['general'])."""
        low = (goal or "").strip().lower()
        if not low:
            return ["general"]
        # Avoid false-positive "folder" matches from macOS system temp paths (/private/var/folders/...).
        low = re.sub(r"(?:/private)?/var/folders/", "/tmp/", low)
        matched: List[str] = []
        for dom, kws in _DOMAIN_KEYWORDS:
            if any(kw in low for kw in kws):
                if dom not in matched:
                    matched.append(dom)
        return matched or ["general"]

    @staticmethod
    def _extract_media_platform_query(clean: str) -> Tuple[Optional[str], str]:
        """
        Extracts (platform, query) from Spotify/YouTube media requests such as:
        - 'Open speak now on spotify'
        - 'Play speak now on spotify'
        - 'Put on speak now on spotify'
        - 'Open Spotify and play Beat it from michael jackson'
        - 'Open python asyncio on youtube'
        - 'Open YouTube and search for lofi hip hop'
        """
        s = (clean or "").strip()
        low = s.lower()
        if not s or "podcast" in low or "ambient" in low:
            return None, ""
        if "is open showing search results" in low or low.startswith("target window:"):
            return None, ""

        generic_terms = frozenset({
            "music", "a song", "song", "songs", "something",
            "spotify", "youtube", "a video", "video", "videos", "tab", "youtube tab",
        })

        def _clean_q(raw: str) -> str:
            q = (raw or "").strip().strip("'\".,;:!? ")
            q = re.sub(r"\s+(?:from|by)\s+[a-zA-Z0-9_\s\-]+$", "", q, flags=re.IGNORECASE).strip().strip("'\" ")
            if q.lower() in generic_terms:
                return ""
            return q

        if "spotify" in low:
            patterns = (
                r"(?:open|play|put\s+on|listen\s+to|search(?:\s+for)?)\s+['\"]?([^'\"]+?)['\"]?\s+(?:on|in)\s+spotify\b",
                r"open\s+spotify\s+and\s+(?:play|put\s+on|listen\s+to|search(?:\s+for)?)\s+['\"]?([^'\"]+?)['\"]?$",
                r"spotify\b.*?(?:play|put\s+on|search(?:\s+for)?)\s+['\"]?([^'\"]+?)['\"]?(?:\s+(?:on|in)\s+spotify|$)",
            )
            for pat in patterns:
                m = re.search(pat, s, re.IGNORECASE)
                if m:
                    q = _clean_q(m.group(1))
                    if q:
                        return "spotify", q
            return "spotify", ""

        if "youtube" in low:
            patterns = (
                r"(?:open|play|watch|put\s+on|search(?:\s+for)?|look\s+for|find)\s+['\"]?([^'\"]+?)['\"]?\s+(?:on|in)\s+youtube\b",
                r"open\s+youtube\s+and\s+(?:play|watch|put\s+on|search(?:\s+for)?|look\s+for|find)\s+['\"]?([^'\"]+?)['\"]?$",
                r"youtube\b.*?(?:play|watch|search(?:\s+for)?|look\s+for|find)\s+['\"]?([^'\"]+?)['\"]?(?:\s+(?:on|in)\s+youtube|$)",
            )
            for pat in patterns:
                m = re.search(pat, s, re.IGNORECASE)
                if m:
                    q = _clean_q(m.group(1))
                    if q:
                        return "youtube", q
            return "youtube", ""

        return None, ""

    @classmethod
    def _analyze_objective(cls, objective: str) -> Dict[str, Any]:
        """Classifies domain(s) and extracts structured constraints, audio need, and HITL gates."""
        clean = (objective or "").strip()
        low = clean.lower()

        domains = cls.detect_domains(clean)
        domain = domains[0]

        constraints: Dict[str, Any] = {}
        m_file = re.search(
            r"([/~]?[a-zA-Z0-9_.\-/]+\.(?:txt|md|html|csv|tsv|xlsx|pptx|pdf|py|png|jpg|jpeg|tar\.gz|tgz|zip))",
            clean,
            re.IGNORECASE,
        )
        if m_file:
            constraints["filename"] = m_file.group(1)
        m_slides = re.search(r"\b(\d+)\s*-?\s*slides?\b", low)
        if m_slides:
            constraints["slide_count"] = int(m_slides.group(1))
        m_dur = re.search(r"\b(\d+)\s*-?\s*(?:minutes?|mins?)\b", low)
        if m_dur:
            constraints["duration_minutes"] = int(m_dur.group(1))
        m_time = re.search(r"\b(\d{1,2}:\d{2}(?:\s*[ap]m)?)\b", low)
        if m_time:
            constraints["time"] = m_time.group(1)
        m_email = re.search(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)", clean)
        if m_email:
            constraints["recipient"] = m_email.group(1)
        m_title = re.search(r"(?:titled|called|named)\s+['\"]([^'\"]+)['\"]", clean, re.IGNORECASE)
        if m_title:
            constraints["title"] = m_title.group(1).strip()
        m_q = re.search(r"['\"]([^'\"]+)['\"]", clean)
        if m_q and "title" not in constraints:
            constraints["query"] = m_q.group(1).strip()

        media_plat, media_q = cls._extract_media_platform_query(clean)
        if media_q and "query" not in constraints and "title" not in constraints:
            constraints["query"] = media_q

        needs_audio = any(
            w in low for w in ("play", "listen", "podcast", "ambient", "music", "song", "track", "sound", "audio", "playlist")
        )
        if media_plat == "spotify" and media_q:
            needs_audio = True
        elif (
            media_plat == "youtube"
            and media_q
            and re.search(r"^\s*(?:open|play|watch|put\s+on)\s+", low)
            and "search" not in low
        ):
            needs_audio = True
        if "game" in low:
            needs_audio = False

        hitl_list: List[str] = []
        for action_name, triggers in _HITL_DOMAIN_TRIGGERS:
            if any(t in low for t in triggers):
                hitl_list.append(action_name)
        if domain == "git" and re.search(r"\bpush\b", low) and "git_push" not in hitl_list:
            hitl_list.append("git_push")

        return {
            "domain": domain,
            "domains": domains,
            "required_constraints": constraints,
            "requires_audio_verification": needs_audio,
            "requires_hitl_for": hitl_list,
        }

    def update_subtask(self) -> None:
        """Updates current_subtask based on current_milestone_idx."""
        if self.milestones:
            if self.current_milestone_idx < len(self.milestones):
                self.current_subtask = self.milestones[self.current_milestone_idx]
            else:
                self.current_subtask = "All milestones completed. Summarize outcome for user."
        elif not self.current_subtask:
            self.current_subtask = self.objective
        self.missing_inputs = self.extract_missing_inputs(self.current_subtask)

    def advance_milestone(self) -> None:
        """Marks current milestone as completed and moves to next."""
        if self.milestones and self.current_milestone_idx < len(self.milestones):
            done = self.milestones[self.current_milestone_idx]
            if done not in self.completed_milestones:
                self.completed_milestones.append(done)
            self.current_milestone_idx += 1
            self.update_subtask()

    @classmethod
    def _decompose_element_visual(cls, clean: str, low: str) -> Optional[List[str]]:
        """Semantic coordinate-free milestone decomposition for element-grounded GUI tasks."""
        q_m = re.search(r"['\"]([^'\"]+)['\"]", clean)
        quoted = q_m.group(1).strip() if q_m else ""

        if "is open showing search results" in low:
            if "spotify" in low:
                return [f"Click Play Button for '{quoted}'" if quoted else "Click Play Button"]
            if "youtube" in low:
                return [f"Click Play First Video Button for '{quoted}'" if quoted else "Click Play First Video Button"]

        media_plat, media_q = cls._extract_media_platform_query(clean)

        if (
            (media_plat == "spotify" and media_q)
            or ("spotify" in low and ("play" in low or "search" in low or "put on" in low) and "podcast" not in low)
        ):
            q_label = quoted or media_q or "requested music"
            return [
                "Open Spotify",
                f"Search for '{q_label}' in Search Input",
                "Click Play Button",
            ]

        if (
            (media_plat == "youtube" and media_q)
            or ("youtube" in low and ("play" in low or "search" in low or "find" in low or "look for" in low or "tab" in low))
        ):
            q_label = quoted or media_q or "requested video"
            if "browser" in low or "youtube tab" in low:
                return [
                    "Open Browser",
                    "Click YouTube Tab Button",
                    f"Search for '{q_label}' in Search Bar",
                    "Click Play First Video Button",
                ]
            return [
                "Open YouTube",
                f"Search for '{q_label}' in Search Bar",
                "Click Play First Video Button",
            ]

        if "browser" in low and ("search" in low or "article" in low or "documentation" in low or "docs" in low or "weather" in low):
            q_label = quoted or ("weather" if "weather" in low else "requested query")
            steps = ["Open Browser", f"Search for '{q_label}' in Search Bar"]
            if "article" in low or "first result" in low or "documentation" in low or "docs" in low:
                steps.append("Click Open First Result Article Button")
            return steps

        if "calendar" in low or ("event" in low and "save" in low and "mail" not in low):
            return [
                "Open Calendar",
                "Enter Calendar Event Title, Date, Time, and Duration",
                "Click Save Event Button",
            ]

        if "presentation" in low or "slides" in low or "slide" in low:
            slides_n = cls._analyze_objective(clean)["required_constraints"].get("slide_count")
            slide_targets: List[str] = []
            for m_q in re.finditer(
                r"(?:add\s+slide\s*(?:button)?\s*(?:and|,)?\s*type|slide\s*\d*\s*[:=]?)\s*['\"]([^'\"]+)['\"]",
                clean,
                re.IGNORECASE,
            ):
                txt = m_q.group(1).strip()
                if txt and txt not in slide_targets:
                    slide_targets.append(txt)
            if not slide_targets:
                all_quotes = [q.strip() for q in re.findall(r"['\"]([^'\"]+)['\"]", clean) if q.strip()]
                if len(all_quotes) >= 2 and "title" in low:
                    slide_targets = all_quotes[1:]
            title_m = re.search(
                r"title(?:\s+input)?(?:\s+and\s+type|\s*[:=])?\s*['\"]([^'\"]+)['\"]",
                clean,
                re.IGNORECASE,
            )
            title_step = f"Enter Presentation Title '{title_m.group(1).strip()}'" if title_m else "Enter Presentation Title"
            if slide_targets:
                slide_steps = [f"Add slide {idx + 1}: '{txt}'" for idx, txt in enumerate(slide_targets)]
            else:
                slide_steps = [f"Add {slides_n} slides" if slides_n else "Add presentation slides"]
            return [
                "Open Presentation",
                title_step,
                *slide_steps,
                "Click Save to Desktop Button",
            ]

        if "editor" in low or "text editor" in low or ("filename" in low and "save" in low):
            return [
                "Open Editor",
                "Enter Filename and Text Content",
                "Click Save Button",
            ]

        if "mail" in low and "draft" in low:
            return [
                "Open Mail",
                "Enter Email To, Subject, and Body",
                "Click Save Draft Button",
            ]

        if ("clock" in low or "timer" in low or "pomodoro" in low) and ("start" in low or "set" in low or "open" in low):
            return [
                "Open Clock",
                "Enter Timer Duration",
                "Click Start Timer Button",
            ]

        if ("game" in low or "quick puzzle" in low) and ("round" in low or "move" in low or "play" in low or "open" in low):
            return [
                "Open Game",
                "Click Start New Round Button",
                "Click Make Move Button",
            ]

        return None

    @classmethod
    def decompose_goal(cls, objective: str, grounding_mode: str = "coordinates") -> List[str]:
        """
        Data-driven LongHorizon goal decomposition across all 20 daily desktop domains.
        Breaks compound workflows into verifiable milestones without generic fallbacks.
        """
        clean = objective.strip()
        low = clean.lower()

        if grounding_mode == "element":
            vis_steps = cls._decompose_element_visual(clean, low)
            if vis_steps:
                return vis_steps

        # 0. Visual handoff continuation (dynamic handoff_to_gui or already-open search results)
        if low.startswith("target window:"):
            return [clean]
        if "is open showing search results" in low:
            q_m = re.search(r"['\"]([^'\"]+)['\"]", clean)
            q_lbl = q_m.group(1).strip() if q_m else ""
            if "spotify" in low:
                return [
                    f"Click the Play button to start playing '{q_lbl}'"
                    if q_lbl
                    else "Click the Play button to start playback"
                ]
            if "youtube" in low:
                return [
                    f"Click the first matching video for '{q_lbl}' to start playback"
                    if q_lbl
                    else "Click the first matching video to start playback"
                ]

        media_plat, media_q = cls._extract_media_platform_query(clean)

        # 1. Visual Spotify playback workflow (coordinate-free)
        if (
            (media_plat == "spotify" and media_q)
            or ("spotify" in low and ("play" in low or "search" in low or "put on" in low) and "podcast" not in low)
        ):
            raw_title = media_q
            if raw_title:
                track_title = " ".join(
                    w.upper() if len(w) <= 3 and w.isalpha() and w.isupper() else w.capitalize()
                    for w in raw_title.split()
                )
                type_step = f"Type '{track_title}' and press Enter to search"
            else:
                type_step = "Type the requested song and press Enter to search"
            return [
                "Open Spotify (spotify.com) and focus window",
                "Take screenshot to visually inspect the UI",
                "Move cursor to the search bar",
                "Click the search bar input to focus it",
                type_step,
                "Wait (2s) for songs to load",
                "Take screenshot to visually inspect where the play button is",
                "Move cursor to the play button",
                "Click the play button to start playback",
            ]

        # 2. Visual YouTube workflow (coordinate-free)
        if (
            (media_plat == "youtube" and media_q)
            or ("youtube" in low and ("play" in low or "search" in low or "find" in low or "look for" in low))
        ) and "ambient" not in low and "podcast" not in low:
            yt_query = media_q
            yt_query_clean = " ".join(w.capitalize() for w in yt_query.split()) if yt_query else ""
            type_step = (
                f"Type '{yt_query_clean}' and press Enter to search"
                if yt_query_clean
                else "Type the requested search query and press Enter to search"
            )
            click_step = (
                f"Click the '{yt_query_clean}' video to start playback"
                if ("play" in low or "watch" in low or "listen" in low or (media_plat == "youtube" and re.search(r"^\s*open\s+", low) and "search" not in low))
                else (
                    f"Click the '{yt_query_clean}' video"
                    if yt_query_clean
                    else "Click the matching video result"
                )
            )
            return [
                "Open YouTube (https://www.youtube.com) and focus window",
                "Take screenshot to inspect the YouTube UI and wait for page to load",
                "Locate search bar, move cursor and click to focus",
                type_step,
                "Wait for videos to load",
                click_step,
            ]

        # 3. Generic multi-action GUI command
        if "take a screenshot" in low and ("move" in low or "click" in low) and "type" in low:
            app_match = re.search(r"open\s+([a-zA-Z0-9_\-\.]+)", low)
            app_name = app_match.group(1) if app_match else "application"
            type_match = re.search(r"type\s+[\"']?([^\"'\n]+)[\"']?", low)
            type_text = type_match.group(1).strip() if type_match else ""
            type_step = f"Type '{type_text}' and press Enter to search" if type_text else "Type the requested text and press Enter"
            return [
                f"Open {app_name} and focus window",
                "Take screenshot to inspect the active desktop window and wait for page to load",
                "Locate search bar, move mouse and click to focus (x=300, y=40)",
                type_step,
                "Wait for results to load",
                "Click the top result (x=350, y=220)",
            ]

        # 4. Compound email workflow
        if ("check" in low and "email" in low) and ("delete spam" in low or "clean spam" in low):
            return ["Check new emails in Inbox", "Delete spam messages"]
        if ("check" in low and ("email" in low or "inbox" in low)) and "draft" in low:
            draft_idx = low.find("draft")
            return ["Check unread emails in Inbox", clean[draft_idx:].strip()]

        # 5. Browser + playback compound workflow
        if "open browser" in low and ("play" in low or "video" in low):
            return ["Open browser", clean]

        # 6. Data-driven domain decomposition for compound multi-step daily tasks
        domain = cls._analyze_objective(clean)["domain"]
        repo_m = re.search(r"([/~][a-zA-Z0-9_.\-/]+)", clean)
        repo_suffix = f" in {repo_m.group(1)}" if repo_m else ""
        msg_m = re.search(r"(?:message|saying|-m)\s+['\"]([^'\"]+)['\"]", clean, re.IGNORECASE)
        msg_suffix = f" with message '{msg_m.group(1)}'" if msg_m else ""
        pkg_m = re.search(
            r"(?:pip3?\s+(?:install|download|search)|(?:search|download|install)(?:\s+package)?|package)\s+([a-zA-Z0-9_.\-]+)",
            clean,
            re.IGNORECASE,
        )
        pkg_name = f" {pkg_m.group(1)}" if pkg_m else " metadata"
        dest_m = re.search(r"into\s+([/~][a-zA-Z0-9_.\-/]+)", clean, re.IGNORECASE)
        dest_suffix = f" into {dest_m.group(1)}" if dest_m else ""

        sp_m = re.search(r"([/~]?[a-zA-Z0-9_\-\/\.]+\.(?:csv|tsv|xlsx))", clean, re.IGNORECASE)
        sp_suffix = f" {sp_m.group(1)}" if sp_m else ""
        compound_table: Dict[str, List[Tuple[Tuple[str, ...], List[str]]]] = {
            "git": [
                (("status", "commit", "push"), [
                    f"Check git repository status{repo_suffix}",
                    f"Commit local changes{repo_suffix}{msg_suffix}",
                    f"Push commits to remote{repo_suffix}",
                ]),
                (("commit", "push"), [
                    f"Commit local changes{repo_suffix}{msg_suffix}",
                    f"Push commits to remote{repo_suffix}",
                ]),
                (("status", "commit"), [
                    f"Check git repository status{repo_suffix}",
                    f"Commit local changes{repo_suffix}{msg_suffix}",
                ]),
            ],
            "packages": [
                (("search", "install"), [f"Search package{pkg_name}", f"Install package{pkg_name}"]),
                (("search", "download"), [f"Search package{pkg_name}", f"Download package{pkg_name}{dest_suffix}"]),
            ],
            "spreadsheet": [
                (("append", "sum"), [
                    f"Update spreadsheet{sp_suffix} by appending requested rows",
                    f"Update spreadsheet{sp_suffix} by summing requested column",
                ]),
                (("append", "total"), [
                    f"Update spreadsheet{sp_suffix} by appending requested rows",
                    f"Update spreadsheet{sp_suffix} by calculating column totals",
                ]),
            ],
            "backup_update": [
                (("backup", "update"), ["Create verified backup archive", "Run system update"]),
            ],
            "passwords": [
                (("lookup", "login"), ["Lookup vault entry (masked)", "Log into account"]),
            ],
            "shopping": [
                (("compare", "checkout"), ["Compare product prices", "Complete checkout order"]),
            ],
            "banking": [
                (("balance", "pay"), ["Check bank account balance", "Pay requested bill"]),
            ],
        }
        for req_words, steps in compound_table.get(domain, []):
            if all(re.search(rf"\b{re.escape(w)}(?:m?(?:ing|ed)|s)?\b", low) for w in req_words):
                return steps

        if domain == "files" and "create folder" in low and "rename" in low and "move" in low:
            parts = [p.strip() for p in re.split(r",\s*and\s+|,\s*|\s+and\s+", clean) if p.strip()]
            if len(parts) >= 3:
                return parts

        if domain == "code" and ("edit_file" in low or "create_file" in low or "fix" in low) and ("pytest" in low or "bash" in low):
            parts = [
                p.strip(" ,")
                for p in re.split(
                    r",\s*(?:and|then)\s+|,\s*then\b\s*|\s+(?:and|then)\s+|\bthen\b",
                    clean,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )
                if p.strip(" ,")
            ]
            if len(parts) == 2:
                return parts

        return [clean]

    @staticmethod
    def _parse_action_hint_and_missing(subtask: str) -> Tuple[Optional[str], List[str]]:
        """Detects missing required user inputs and returns a high-level domain hint (never exact kwargs)."""
        st = subtask.strip()
        # Avoid false-positive "folder" matches from macOS system temp paths (/private/var/folders/...).
        low = re.sub(r"(?:/private)?/var/folders/", "/tmp/", st.lower())
        if not st or "all milestones completed" in low:
            return "No tool call needed. Summarize the verified outcome for the user.", []

        # --- 1. Email (Draft-Only Safety) ---
        if "delete spam" in low or "clean spam" in low or ("spam" in low and ("delete" in low or "remove" in low or "clear" in low)):
            return "Clean spam messages into Trash using the email spam cleanup tool.", []
        if "sort" in low and ("email" in low or "mail" in low):
            f_match = re.search(r"(?:into|to)\s+(?:the\s+)?([a-zA-Z0-9_\-]+)(?:\s+folder)?", st, re.IGNORECASE)
            if not f_match:
                return "Ask user for missing inputs: target_folder", ["target_folder"]
            return "Sort matching emails into the target folder.", []
        if ("draft" in low or "compose" in low or "write" in low or "send" in low) and ("email" in low or "mail" in low):
            missing: List[str] = []
            to_m = re.search(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)", st)
            if not to_m:
                missing.append("recipient_email")
            subj_m = re.search(r"subject\s+['\"]([^'\"]+)['\"]", st, re.IGNORECASE) or re.search(
                r"about\s+['\"]?([^'\",]+)['\"]?", st, re.IGNORECASE
            )
            body_m = re.search(r"(?:body|saying|message|content)\s+['\"]([^'\"]+)['\"]", st, re.IGNORECASE)
            if not subj_m and not body_m:
                missing.append("email_subject_or_body")
            if missing:
                return f"Ask user for missing inputs: {', '.join(missing)}", missing
            return "Inspect inbox if needed and save an email draft (never send) using tool parameters.", []
        if re.search(r"\bread\b", low) and ("email" in low or "message" in low or "mail" in low) and "unread" not in low and "news" not in low:
            id_m = re.search(r"\b(msg_\d+|email_\d+)\b", st, re.IGNORECASE)
            sender_m = re.search(r"\bfrom\s+([a-zA-Z0-9_.+-]+(?:@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)?)", st, re.IGNORECASE)
            if id_m or sender_m:
                return "Read the matching email message.", []
            return "Ask user for missing inputs: email_id_or_sender", ["email_id_or_sender"]
        if ("check" in low or "list" in low or "unread" in low) and ("email" in low or "inbox" in low or "mail" in low):
            return "Inspect messages in the requested mail folder.", []

        # --- 2. Extended Daily Domains (Git, Packages, Backups, Images, Calls, Auth, Shopping, Finance, Games) ---
        if re.search(r"\bgit\b|\bgit_", low) or "commit" in low or ("push" in low and "remote" in low):
            if "push" in low:
                return "Push local repository commits to remote using git_push.", []
            if "commit" in low:
                msg_m = re.search(r"(?:message|saying|-m)\s+['\"]([^'\"]+)['\"]", st, re.IGNORECASE) or re.search(r"['\"]([^'\"]+)['\"]", st)
                if not msg_m:
                    return "Ask user for missing inputs: commit_message", ["commit_message"]
                return "Stage and commit changes in the target git repository.", []
            return "Inspect git repository status.", []

        if "package" in low or "pip " in low or "pip3 " in low:
            pkg_m = re.search(
                r"(?:pip3?\s+(?:install|download|search)|(?:search|download|install)(?:\s+package)?|package)\s+([a-zA-Z0-9_.\-]+)",
                st,
                re.IGNORECASE,
            )
            if not pkg_m:
                return "Ask user for missing inputs: package_name", ["package_name"]
            if "install" in low:
                return "Install the requested package using install_package.", []
            if "download" in low:
                return "Download the requested package archive into dest_dir using download_package (do NOT install).", []
            return "Search package metadata in the requested ecosystem.", []

        if "backup" in low:
            paths = re.findall(r"([/~][a-zA-Z0-9_.\-/]+)", st)
            if len(paths) >= 2:
                return "Create a verified backup archive from the source directory.", []
            return "Ask user for missing inputs: source_dir, dest_archive", ["source_dir", "dest_archive"]
        if "system update" in low or "apt upgrade" in low or "software update" in low:
            return "Run the requested system package update using run_system_update.", []

        if ("image" in low or "photo" in low) and any(op in low for op in ("resize", "crop", "grayscale", "greyscale", "annotate", "edit")):
            paths = re.findall(r"([/~]?[a-zA-Z0-9_.\-/]+\.(?:png|jpg|jpeg|webp|bmp))", st, re.IGNORECASE)
            if len(paths) < 2:
                return "Ask user for missing inputs: source_path, output_path", ["source_path", "output_path"]
            return "Apply the requested image edit operation and save to output path.", []

        if "video call" in low or "join call" in low or "join meeting" in low or "zoom" in low or "google meet" in low:
            id_m = re.search(r"(https?://\S+|[a-zA-Z0-9_\-]{4,})", st.split()[-1]) if st.split() else None
            if not id_m or id_m.group(1).lower() in ("call", "meeting", "zoom", "meet", "teams"):
                return "Ask user for missing inputs: meeting_id_or_url", ["meeting_id_or_url"]
            return "Join the requested video call using join_video_call.", []

        if ("chat" in low or "slack" in low or "discord" in low or "whatsapp" in low) and ("send" in low or "draft" in low or "message" in low):
            msg_m = re.search(r"['\"]([^'\"]+)['\"]", st)
            if not msg_m:
                if "open" in low:
                    return "Open the requested communication platform.", []
                return "Ask user for missing inputs: channel_or_contact, message", ["channel_or_contact", "message"]
            return "Save a chat draft or send the chat message using tool parameters.", []

        if "password" in low or "vault" in low or "1password" in low or "bitwarden" in low or "keepass" in low or "login" in low or "log in" in low:
            svc_m = re.search(r"(?:for|into|to)\s+([a-zA-Z0-9_.\-]+)", st, re.IGNORECASE)
            if not svc_m:
                return "Ask user for missing inputs: service", ["service"]
            if "login" in low or "log in" in low:
                return "Ask user for missing inputs: username", ["username"]
            return "Look up the masked password vault metadata for the requested service.", []

        if "compare price" in low or "prices for" in low:
            q_m = re.search(r"(?:for|of)\s+(.+)$", st, re.IGNORECASE)
            if not q_m:
                return "Ask user for missing inputs: product_query", ["product_query"]
            return "Compare product prices across available offers.", []
        if "checkout" in low or "place order" in low or "buy " in low:
            return "Ask user for missing inputs: merchant, item", ["merchant", "item"]

        if "bank balance" in low or "checking balance" in low or "account balance" in low:
            return "Check the requested bank account balance.", []
        if "pay bill" in low or "pay the bill" in low or ("pay " in low and "$" in low):
            amt_m = re.search(r"\$?\s*([0-9]+(?:\.[0-9]{1,2})?)", st)
            if not amt_m:
                return "Ask user for missing inputs: payee, amount", ["payee", "amount"]
            return "Ask user for missing inputs: payee", ["payee"]

        if "launch game" in low or ("launch" in low and "game" in low):
            g_m = re.search(r"(?:game|launch)\s+['\"]?([a-zA-Z0-9_.\-/]+)['\"]?", st, re.IGNORECASE)
            if not g_m or g_m.group(1).lower() == "game":
                return "Ask user for missing inputs: game_name_or_path", ["game_name_or_path"]
            return "Launch the requested game executable.", []

        # --- 3. Web Browsing & Searching ---
        if "tutorial" in low:
            t_m = re.search(r"tutorials?\s+(?:on|for|about)\s+(.+)$", st, re.IGNORECASE)
            if not t_m:
                return "Ask user for missing inputs: tutorial_topic", ["tutorial_topic"]
            return "Look up tutorials on the requested topic.", []
        if "news" in low or "headline" in low:
            return "Retrieve recent news headlines on the requested topic.", []
        if "documentation" in low or "docs" in low:
            doc_m = re.search(r"(?:for|on|about)\s+([a-zA-Z0-9_\-\.]+)(?:\s+([a-zA-Z0-9_\-\.]+))?", st, re.IGNORECASE)
            if not doc_m:
                return "Ask user for missing inputs: doc_topic", ["doc_topic"]
            return "Check official documentation for the requested topic.", []
        if "quick answer" in low or "quick question" in low or low.startswith(("what is ", "how much is ", "calculate ")):
            return "Look up or compute the answer using quick_answer.", []

        # --- 4. Documents, Notes, Reports, Presentations & Spreadsheets ---
        if ("presentation" in low or "slides" in low) and ("create" in low or "make" in low or "draft" in low):
            t_m = re.search(r"about\s+([a-zA-Z0-9_\s\-]+?)(?:\s+and\s+|\s+with\s+|$)", st, re.IGNORECASE)
            if not t_m:
                return "Ask user for missing inputs: presentation_topic", ["presentation_topic"]
            return "Create the requested presentation deck with explicit slides.", []
        if "update" in low and ("spreadsheet" in low or ".csv" in low or ".xlsx" in low):
            p_m = re.search(r"([a-zA-Z0-9_\-\/\.]+(?:\.csv|\.tsv|\.xlsx))", st, re.IGNORECASE)
            if not p_m:
                return "Ask user for missing inputs: spreadsheet_path", ["spreadsheet_path"]
            return "Update the spreadsheet rows and compute requested column totals.", []
        if "spreadsheet" in low or ".csv" in low or ".xlsx" in low:
            p_m = re.search(r"([a-zA-Z0-9_\-\/\.]+(?:\.csv|\.tsv|\.xlsx))", st, re.IGNORECASE)
            if not p_m:
                return "Ask user for missing inputs: spreadsheet_path", ["spreadsheet_path"]
            return "Create the requested spreadsheet file.", []
        if "note" in low and ("take" in low or "save" in low or "write" in low or "create" in low or "add" in low):
            t_m = re.search(r"(?:titled|called|named)\s+['\"]([^'\"]+)['\"]", st, re.IGNORECASE)
            c_m = re.search(r"(?:content|saying|with|about|:)\s+['\"]?([^'\"]+)['\"]?$", st, re.IGNORECASE)
            if not t_m and not c_m:
                return "Ask user for missing inputs: note_content", ["note_content"]
            return "Save the requested note.", []
        if "report" in low and ("draft" in low or "write" in low or "create" in low):
            t_m = re.search(r"(?:titled|called|named)\s+['\"]([^'\"]+)['\"]", st, re.IGNORECASE)
            c_m = re.search(r"(?:content|summary|saying|with|:)\s+['\"]?([^'\"]+)['\"]?$", st, re.IGNORECASE)
            if not t_m and not c_m:
                return "Ask user for missing inputs: report_title_or_content", ["report_title_or_content"]
            return "Draft the requested report document.", []
        if ("review" in low or "inspect" in low) and ("document" in low or "shared" in low or "report" in low or "file" in low):
            p_m = re.search(r"([\/~][a-zA-Z0-9_\-\/\.]+|[a-zA-Z0-9_\-]+\.(?:md|txt|csv|html|docx|odt))", st)
            if not p_m:
                return "Ask user for missing inputs: document_path", ["document_path"]
            return "Inspect and review the requested document.", []
        if ("find" in low or "look for" in low or "locate" in low) and ("document" in low or "presentation" in low or "powerpoint" in low or "pdf" in low):
            return "Search for matching documents on disk.", []
        if "weather" in low:
            return "Look up the requested weather information.", []
        if ("timer" in low or "pomodoro" in low or "alarm" in low) and ("set" in low or "start" in low):
            m_m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:-?\s*(?:minute|min))", low)
            if not m_m:
                return "Ask user for missing inputs: timer_duration", ["timer_duration"]
            return "Start a validated timer for the requested duration.", []

        # --- 5. Messaging Channels ---
        for plat in ("discord", "teams", "whatsapp", "slack"):
            if plat in low:
                return f"Open the {plat.title()} communication channel.", []
        if "communication" in low and ("open" in low or "channel" in low):
            return "Ask user for missing inputs: communication_platform", ["communication_platform"]

        # --- 6. Files & Folders ---
        _win_or_posix_path = r"(?:[A-Za-z]:\\[^\s'\"`,;]+|(?<!\w)(?:/|~/)[a-zA-Z0-9_\-\/\.]+)"
        if "create" in low and ("folder" in low or "directory" in low):
            p_m = re.search(
                rf"(?:named|called|at|path)\s+['\"]?({_win_or_posix_path}|[a-zA-Z0-9_\-\/\.]+)['\"]?|(?:folder|directory)\s+['\"]?({_win_or_posix_path})['\"]?",
                st,
                re.IGNORECASE,
            )
            f_path = (p_m.group(1) or p_m.group(2)) if p_m else ""
            if not f_path:
                return "Ask user for missing inputs: folder_path", ["folder_path"]
            return "Create the requested directory.", []
        if "organize" in low and "download" in low:
            return "Organize files in the Downloads folder by category.", []
        if "rename" in low:
            paths = re.findall(rf"['\"]([^'\"]+)['\"]|({_win_or_posix_path}|[a-zA-Z0-9_\-]+\.[a-zA-Z0-9]+)", st)
            flat = [a or b for a, b in paths if (a or b)]
            if len(flat) >= 2:
                return "Rename the specified file to its new name.", []
            return "Ask user for missing inputs: source_path, new_name", ["source_path", "new_name"]
        if "empty" in low and "trash" in low:
            return "Empty the Trash directory using empty_trash.", []
        if "trash" in low and ("move" in low or "delete" in low):
            p_m = re.search(rf"({_win_or_posix_path}|[a-zA-Z0-9_\-]+\.[a-zA-Z0-9]+)", st)
            if p_m:
                return "Move the specified file to Trash.", []
            return "Ask user for missing inputs: file_path", ["file_path"]
        if "move" in low and ("file" in low or "directory" in low or "folder" in low or "/" in low or "\\" in low) and "cursor" not in low and "mouse" not in low:
            paths = re.findall(rf"({_win_or_posix_path}|[a-zA-Z0-9_\-]+\.[a-zA-Z0-9]+)", st)
            if len(paths) >= 2:
                return "Move the file to the destination directory.", []
            return "Ask user for missing inputs: src_path, dest_dir", ["src_path", "dest_dir"]

        # --- 7. Calendar & To-Do Lists ---
        if ("complete" in low or "tick" in low or "check off" in low or "finish" in low or "mark" in low) and ("todo" in low or "to-do" in low or "task" in low):
            q_m = re.search(r"['\"]([^'\"]+)['\"]|\b(todo_\d+)\b", st, re.IGNORECASE)
            if not q_m:
                return "Ask user for missing inputs: task_id_or_query", ["task_id_or_query"]
            return "Mark the matching to-do item complete.", []
        if ("add" in low or "create" in low) and ("todo" in low or "to-do" in low or "task" in low):
            q_m = re.search(r"['\"]([^'\"]+)['\"]|(?:task|todo|to-do)\s+(.+)$", st, re.IGNORECASE)
            if not q_m:
                return "Ask user for missing inputs: todo_task", ["todo_task"]
            return "Add the requested item to the to-do list.", []
        if ("list" in low or "check" in low or "review" in low) and ("todo" in low or "to-do" in low):
            return "List current to-do items.", []
        if "reminder" in low or "remind me" in low:
            t_m = re.search(r"['\"]([^'\"]+)['\"]|(?:to|about)\s+([a-zA-Z0-9_\s]+?)(?:\s+at\s+|\s*$)", st, re.IGNORECASE)
            at_m = re.search(r"\bat\s+([0-9]{1,2}:[0-9]{2}(?:\s*[APMapm]{2})?)", st)
            missing = []
            if not t_m:
                missing.append("reminder_title")
            if not at_m:
                missing.append("remind_at")
            if missing:
                return f"Ask user for missing inputs: {', '.join(missing)}", missing
            return "Set a reminder for the requested time.", []
        if "meeting" in low and ("add" in low or "schedule" in low or "create" in low or "book" in low):
            t_m = re.search(r"['\"]([^'\"]+)['\"]|(?:titled|called|for)\s+([a-zA-Z0-9_\s]+?)(?:\s+at\s+|\s+from\s+|\s*$)", st, re.IGNORECASE)
            time_m = re.search(r"\b([0-9]{1,2}:[0-9]{2})\b", st)
            missing = []
            if not t_m:
                missing.append("meeting_title")
            if not time_m:
                missing.append("start_time")
            if missing:
                return f"Ask user for missing inputs: {', '.join(missing)}", missing
            return "Add the meeting to the calendar.", []
        if "schedule" in low or "calendar" in low:
            return "Check schedule and upcoming events.", []

        # --- 8. Media & Desktop Primitives ---
        if "podcast" in low:
            q_m = re.search(r"['\"]([^'\"]+)['\"]|podcast\s+(?:about|on|called)?\s*([a-zA-Z0-9_\s]+?)(?:\s+on\s+spotify|\s+on\s+youtube|$)", st, re.IGNORECASE)
            if not q_m or not (q_m.group(1) or q_m.group(2)):
                return "Ask user for missing inputs: podcast_query", ["podcast_query"]
            return "Play the requested podcast and verify audio playback.", []
        if "ambient" in low or "rain sound" in low or "white noise" in low or "ocean sound" in low:
            s_type = next((c for c in ("rain", "white noise", "lofi", "forest", "ocean", "fireplace") if c in low), "")
            if not s_type:
                return "Ask user for missing inputs: sound_type", ["sound_type"]
            return "Play the requested ambient sound and verify audio playback.", []
        if "local media" in low or "local player" in low or "local music" in low:
            return "Play the requested local media file and verify audio playback.", []
        if "open spotify" in low or "spotify.com" in low:
            return "Open Spotify and focus its window.", []
        if "open youtube" in low or "youtube.com" in low:
            return "Open YouTube and focus its window.", []
        if "screenshot" in low or "inspect" in low:
            return "Take a screenshot to inspect the current UI.", []
        if "wait" in low:
            return "Wait briefly for the UI or results to finish loading.", []
        if "move" in low:
            coords = re.findall(r"\b\d+\b", st)
            if len(coords) >= 2 or "search bar" in low or "play" in low or "button" in low:
                return "Move the cursor to the target UI element.", []
            return "Ask user for missing inputs: target_coordinates", ["target_coordinates"]
        if "click" in low:
            coords = re.findall(r"\b\d+\b", st)
            if len(coords) >= 2 or "search bar" in low or "play" in low or "button" in low or "input" in low:
                return "Click the target UI element.", []
            return "Ask user for missing inputs: click_target_or_coordinates", ["click_target_or_coordinates"]
        if "type" in low and ("enter" in low or "search" in low):
            q_match = re.search(r"['\"]([^'\"]+)['\"]", st)
            if q_match:
                return "Type the requested text and submit.", []
            return "Ask user for missing inputs: text_to_type", ["text_to_type"]

        # --- 9. Code & Bash ---
        if "fix" in low or "edit" in low or "replace" in low:
            return "Edit the target source file with the requested fix.", []
        if "bash" in low or "pytest" in low or "run command" in low or "verify tests" in low:
            return "Run the requested verification command via bash.", []
        if "create_file" in low or "create file" in low:
            return "Create the requested file with valid content.", []
        return None, []

    @classmethod
    def extract_missing_inputs(cls, subtask: str) -> List[str]:
        """Returns any missing required user inputs for the given subtask."""
        _, missing = cls._parse_action_hint_and_missing(subtask)
        return missing

    @classmethod
    def get_action_hint(cls, subtask: str) -> Optional[str]:
        """Provides an instruction-specific action hint for compact local models."""
        hint, _ = cls._parse_action_hint_and_missing(subtask)
        return hint


class HermesPromptBuilder:
    """
    Constructs model-native prompt tiers for LiquidAI LFM3-Omni-2B.
    """

    STABLE_IDENTITY = FRIDAY_CORE + (
        "\nUse native <think> tags for optional reasoning. For an action, emit ONE <tool_call> XML block using exact parameter names. Examples:\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>/tmp/notes.txt</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=quick_answer>\n<parameter=question>boiling point of water</parameter>\n"
        "</function>\n</tool_call>\n"
    )

    _CORE_TOOL_SPECS = (
        "Core Files & Shell:\n"
        "<tool_call><function=read_file><parameter=path>/path/to/file</parameter></function></tool_call>\n"
        "<tool_call><function=create_file><parameter=path>/path/to/file</parameter><parameter=content>text</parameter></function></tool_call>\n"
        "<tool_call><function=edit_file><parameter=path>/path/to/file</parameter><parameter=old_str>old</parameter><parameter=new_str>new</parameter></function></tool_call>\n"
        "<tool_call><function=find_files><parameter=pattern>*.txt</parameter></function></tool_call>\n"
        "<tool_call><function=create_folder><parameter=path>/path/to/folder</parameter></function></tool_call>\n"
        "<tool_call><function=bash><parameter=command>pytest -q</parameter></function></tool_call>"
    )

    _RULES_BLOCK = (
        "Rules:\n"
        "1. Execute Current Subtask using real values from Goal; ask user if Missing Inputs are listed. "
        "Use update_spreadsheet (not create_spreadsheet) to append or total existing sheets.\n"
        "2. NEVER send emails; only use draft_email. Always emit the <tool_call> for the requested tool "
        "(never narrate or ask in plain text); the safety gate handles confirmation automatically. "
        "Only reply in plain text without <tool_call> if Missing Inputs are listed.\n"
        "3. For each pending subtask emit one allowed tool call and wait for its result. Do NOT stop until all milestones pass.\n"
        "4. Never use emojis."
    )

    _GUI_CAPABLE_DOMAINS = frozenset({
        "media", "browser", "calendar", "document", "documents", "presentation", "game",
    })

    _ALL_TOOL_SPECS: Dict[str, str] = {
        # 1. Email
        "check_email": (
            "<tool_call><function=check_email><parameter=folder>Inbox</parameter><parameter=unread_only>true</parameter></function></tool_call>\n"
            "<example>check_email(folder=\"Inbox\", unread_only=true)</example>"
        ),
        "read_email": (
            "<tool_call><function=read_email><parameter=email_id>1</parameter><parameter=sender>alex@example.com</parameter><parameter=subject>Hello</parameter></function></tool_call>\n"
            "<example>read_email(email_id=\"1\", sender=\"alex@example.com\")</example>"
        ),
        "draft_email": (
            "<tool_call><function=draft_email><parameter=to>alex@example.com</parameter><parameter=subject>Q4 Update</parameter><parameter=body>Metrics look solid.</parameter></function></tool_call>\n"
            "<example>draft_email(to=\"alex@example.com\", subject=\"Q4 Update\", body=\"Metrics look solid.\")</example>"
        ),
        "sort_email": (
            "<tool_call><function=sort_email><parameter=target_folder>Archive</parameter></function></tool_call>\n"
            "<example>sort_email(target_folder=\"Archive\")</example>"
        ),
        "delete_spam": (
            "<tool_call><function=delete_spam></function></tool_call>\n"
            "<example>delete_spam()</example>"
        ),
        "send_email": (
            "<tool_call><function=send_email><parameter=to>alex@example.com</parameter><parameter=subject>Hello</parameter><parameter=body>Message</parameter></function></tool_call>\n"
            "<example>send_email(to=\"alex@example.com\", subject=\"Hello\", body=\"Message\")</example>"
        ),
        # 2. Web & Search
        "search": (
            "<tool_call><function=search><parameter=query>weather</parameter></function></tool_call>\n"
            "<example>search(query=\"weather in Austin\")</example>"
        ),
        "lookup_tutorial": (
            "<tool_call><function=lookup_tutorial><parameter=topic>python asyncio</parameter></function></tool_call>\n"
            "<example>lookup_tutorial(topic=\"python asyncio\")</example>"
        ),
        "read_news": (
            "<tool_call><function=read_news><parameter=topic>technology</parameter></function></tool_call>\n"
            "<example>read_news(topic=\"technology\")</example>"
        ),
        "quick_answer": (
            "<tool_call><function=quick_answer><parameter=question>capital of France</parameter></function></tool_call>\n"
            "<example>quick_answer(question=\"capital of France\")</example>"
        ),
        "check_documentation": (
            "<tool_call><function=check_documentation><parameter=topic>python</parameter><parameter=query>pathlib</parameter></function></tool_call>\n"
            "<example>check_documentation(topic=\"python\", query=\"pathlib\")</example>"
        ),
        "open_url": (
            "<tool_call><function=open_url><parameter=url>https://example.com</parameter></function></tool_call>\n"
            "<example>open_url(url=\"https://example.com\")</example>"
        ),
        "get_web_content": (
            "<tool_call><function=get_web_content><parameter=url>https://example.com</parameter></function></tool_call>\n"
            "<example>get_web_content(url=\"https://example.com\")</example>"
        ),
        # 3. Documents & Spreadsheets
        "find_documents": (
            "<tool_call><function=find_documents><parameter=query>report</parameter></function></tool_call>\n"
            "<example>find_documents(query=\"budget report\")</example>"
        ),
        "take_note": (
            "<tool_call><function=take_note><parameter=title>Note</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<example>take_note(title=\"Standup\", content=\"Shipped v2\")</example>"
        ),
        "list_notes": (
            "<tool_call><function=list_notes><parameter=query></parameter></function></tool_call>\n"
            "<example>list_notes(query=\"standup\")</example>"
        ),
        "draft_report": (
            "<tool_call><function=draft_report><parameter=title>Report</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<example>draft_report(title=\"Q4 Summary\", content=\"Uptime 99.9%\")</example>"
        ),
        "create_spreadsheet": (
            "<tool_call><function=create_spreadsheet><parameter=path>/path/to/sheet.csv</parameter><parameter=headers>[\"Item\",\"Cat\",\"Amount\"]</parameter><parameter=rows>[[\"Pen\",\"Office\",2]]</parameter></function></tool_call>\n"
            "<example>create_spreadsheet(path=\"/tmp/sheet.csv\", headers=[\"Item\",\"Cost\"], rows=[[\"Pen\",2]])</example>"
        ),
        "update_spreadsheet": (
            "<tool_call><function=update_spreadsheet><parameter=path>/tmp/budget.csv</parameter><parameter=append_rows>[[\"Chair\",\"Office\",250]]</parameter><parameter=sum_column>Cost</parameter></function></tool_call>\n"
            "<example>update_spreadsheet(path=\"/tmp/budget.csv\", append_rows=[[\"Chair\",\"Office\",250]], sum_column=\"Cost\")</example>"
        ),
        "read_spreadsheet": (
            "<tool_call><function=read_spreadsheet><parameter=path>/path/to/sheet.csv</parameter></function></tool_call>\n"
            "<example>read_spreadsheet(path=\"/tmp/budget.csv\")</example>"
        ),
        "create_presentation": (
            "<tool_call><function=create_presentation><parameter=path>/path/to/deck.html</parameter><parameter=title>Deck</parameter><parameter=slides>[\"Slide 1\"]</parameter></function></tool_call>\n"
            "<example>create_presentation(path=\"/tmp/deck.html\", title=\"Roadmap\", slides=[\"Goals\",\"Metrics\"])</example>"
        ),
        "review_document": (
            "<tool_call><function=review_document><parameter=path>/path/to/doc.txt</parameter></function></tool_call>\n"
            "<example>review_document(path=\"/tmp/doc.txt\")</example>"
        ),
        # 4. Calls & Messaging
        "join_video_call": (
            "<tool_call><function=join_video_call><parameter=platform>video_platform</parameter><parameter=meeting_id_or_url>room-id</parameter></function></tool_call>\n"
            "<example>join_video_call(platform=\"zoom\", meeting_id_or_url=\"123-456-789\")</example>"
        ),
        "send_chat_message": (
            "<tool_call><function=send_chat_message><parameter=platform>slack</parameter><parameter=channel_or_contact>#engineering</parameter><parameter=message>Standup in 5m</parameter><parameter=draft_only>true</parameter></function></tool_call>\n"
            "<example>send_chat_message(platform=\"slack\", channel_or_contact=\"#engineering\", message=\"Standup in 5m\", draft_only=true)</example>"
        ),
        "open_slack": (
            "<tool_call><function=open_slack></function></tool_call>\n"
            "<example>open_slack()</example>"
        ),
        "open_discord": (
            "<tool_call><function=open_discord></function></tool_call>\n"
            "<example>open_discord()</example>"
        ),
        "open_teams": (
            "<tool_call><function=open_teams></function></tool_call>\n"
            "<example>open_teams()</example>"
        ),
        "open_whatsapp": (
            "<tool_call><function=open_whatsapp></function></tool_call>\n"
            "<example>open_whatsapp()</example>"
        ),
        "open_communication_channel": (
            "<tool_call><function=open_communication_channel><parameter=platform>slack</parameter><parameter=channel>#general</parameter></function></tool_call>\n"
            "<example>open_communication_channel(platform=\"slack\", channel=\"#general\")</example>"
        ),
        # 5. Files & Shell
        "read_file": (
            "<tool_call><function=read_file><parameter=path>/path/to/file</parameter></function></tool_call>\n"
            "<example>read_file(path=\"/tmp/notes.txt\")</example>"
        ),
        "create_file": (
            "<tool_call><function=create_file><parameter=path>/path/to/file</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<example>create_file(path=\"/tmp/notes.txt\", content=\"Hello\")</example>"
        ),
        "write_file": (
            "<tool_call><function=write_file><parameter=path>/path/to/file</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<example>write_file(path=\"/tmp/notes.txt\", content=\"Hello\")</example>"
        ),
        "edit_file": (
            "<tool_call><function=edit_file><parameter=path>/path/to/file</parameter><parameter=old_str>old</parameter><parameter=new_str>new</parameter></function></tool_call>\n"
            "<example>edit_file(path=\"/tmp/app.py\", old_str=\"a - b\", new_str=\"a + b\")</example>"
        ),
        "append_file": (
            "<tool_call><function=append_file><parameter=path>/path/to/file</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<example>append_file(path=\"/tmp/log.txt\", content=\"Done\\n\")</example>"
        ),
        "list_files": (
            "<tool_call><function=list_files><parameter=path>.</parameter><parameter=pattern>*</parameter></function></tool_call>\n"
            "<example>list_files(path=\"/tmp\", pattern=\"*.csv\")</example>"
        ),
        "find_files": (
            "<tool_call><function=find_files><parameter=pattern>*.txt</parameter></function></tool_call>\n"
            "<example>find_files(pattern=\"*.txt\")</example>"
        ),
        "create_folder": (
            "<tool_call><function=create_folder><parameter=path>/path/to/folder</parameter></function></tool_call>\n"
            "<example>create_folder(path=\"/tmp/archive\")</example>"
        ),
        "rename_file": (
            "<tool_call><function=rename_file><parameter=path>/path/to/src_path</parameter><parameter=new_name>new_name</parameter></function></tool_call>\n"
            "<example>rename_file(path=\"/tmp/old.txt\", new_name=\"new.txt\")</example>"
        ),
        "move_file": (
            "<tool_call><function=move_file><parameter=src_path>/path/to/src_path</parameter><parameter=dest_dir>/path/to/dest_dir</parameter></function></tool_call>\n"
            "<example>move_file(src_path=\"/tmp/a.txt\", dest_dir=\"/tmp/archive\")</example>"
        ),
        "organize_downloads": (
            "<tool_call><function=organize_downloads><parameter=downloads_dir>~/Downloads</parameter></function></tool_call>\n"
            "<example>organize_downloads(downloads_dir=\"~/Downloads\")</example>"
        ),
        "organize_files": (
            "<tool_call><function=organize_files><parameter=src_dir>/path/to/src</parameter><parameter=pattern>*.txt</parameter><parameter=dest_dir>/path/to/dest</parameter></function></tool_call>\n"
            "<example>organize_files(src_dir=\"/tmp/in\", pattern=\"*.txt\", dest_dir=\"/tmp/out\")</example>"
        ),
        "move_to_trash": (
            "<tool_call><function=move_to_trash><parameter=path>/path/to/file</parameter></function></tool_call>\n"
            "<example>move_to_trash(path=\"/tmp/old.log\")</example>"
        ),
        "empty_trash": (
            "<tool_call><function=empty_trash></function></tool_call>\n"
            "<example>empty_trash()</example>"
        ),
        "open_folder": (
            "<tool_call><function=open_folder><parameter=folder_path>/path/to/folder</parameter></function></tool_call>\n"
            "<example>open_folder(folder_path=\"~/Documents\")</example>"
        ),
        "open_file": (
            "<tool_call><function=open_file><parameter=file_path>/path/to/file</parameter></function></tool_call>\n"
            "<example>open_file(file_path=\"/tmp/notes.txt\")</example>"
        ),
        "bash": (
            "<tool_call><function=bash><parameter=command>pytest -q</parameter></function></tool_call>\n"
            "<example>bash(command=\"pytest -q\")</example>"
        ),
        # 6. Calendar, Tasks & Timers
        "check_schedule": (
            "<tool_call><function=check_schedule><parameter=date>2026-01-15</parameter></function></tool_call>\n"
            "<example>check_schedule(date=\"2026-01-15\")</example>"
        ),
        "add_meeting": (
            "<tool_call><function=add_meeting><parameter=title>Sync</parameter><parameter=start_time>09:00</parameter></function></tool_call>\n"
            "<example>add_meeting(title=\"Design Sync\", start_time=\"09:00\")</example>"
        ),
        "set_reminder": (
            "<tool_call><function=set_reminder><parameter=title>Call</parameter><parameter=remind_at>15:00</parameter></function></tool_call>\n"
            "<example>set_reminder(title=\"Call dentist\", remind_at=\"15:00\")</example>"
        ),
        "set_timer": (
            "<tool_call><function=set_timer><parameter=minutes>5</parameter><parameter=label>Tea</parameter></function></tool_call>\n"
            "<example>set_timer(minutes=25, label=\"Focus\")</example>"
        ),
        "add_todo": (
            "<tool_call><function=add_todo><parameter=task>Review</parameter></function></tool_call>\n"
            "<example>add_todo(task=\"Review PR\")</example>"
        ),
        "list_todos": (
            "<tool_call><function=list_todos><parameter=status>all</parameter></function></tool_call>\n"
            "<example>list_todos(status=\"all\")</example>"
        ),
        "complete_todo": (
            "<tool_call><function=complete_todo><parameter=task_id_or_query>Review</parameter></function></tool_call>\n"
            "<example>complete_todo(task_id_or_query=\"Review PR\")</example>"
        ),
        # 7. Media & Images
        "open_spotify": (
            "<tool_call><function=open_spotify><parameter=query>Speak Now</parameter></function></tool_call>\n"
            "<example>open_spotify(query=\"Speak Now\")</example>"
        ),
        "open_youtube": (
            "<tool_call><function=open_youtube><parameter=query>Python asyncio tutorial</parameter></function></tool_call>\n"
            "<example>open_youtube(query=\"Python asyncio tutorial\")</example>"
        ),
        "play_podcast": (
            "<tool_call><function=play_podcast><parameter=query>tech</parameter><parameter=platform>spotify</parameter></function></tool_call>\n"
            "<example>play_podcast(query=\"tech news\", platform=\"spotify\")</example>"
        ),
        "play_ambient_sound": (
            "<tool_call><function=play_ambient_sound><parameter=sound_type>rain</parameter><parameter=platform>youtube</parameter></function></tool_call>\n"
            "<example>play_ambient_sound(sound_type=\"rain\", platform=\"youtube\")</example>"
        ),
        "play_local_media": (
            "<tool_call><function=play_local_media><parameter=file_or_query>track.mp3</parameter></function></tool_call>\n"
            "<example>play_local_media(file_or_query=\"track.mp3\")</example>"
        ),
        "verify_audio_playback": (
            "<tool_call><function=verify_audio_playback><parameter=query>jazz</parameter></function></tool_call>\n"
            "<example>verify_audio_playback(query=\"Speak Now\")</example>"
        ),
        "play_media": (
            "<tool_call><function=play_media></function></tool_call>\n"
            "<example>play_media()</example>"
        ),
        "pause_media": (
            "<tool_call><function=pause_media></function></tool_call>\n"
            "<example>pause_media()</example>"
        ),
        "edit_image": (
            "<tool_call><function=edit_image><parameter=source_path>/tmp/photo.png</parameter><parameter=output_path>/tmp/photo_small.png</parameter><parameter=operation>resize</parameter><parameter=width>80</parameter><parameter=height>40</parameter></function></tool_call>\n"
            "<example>edit_image(path=\"/tmp/photo.png\", output_path=\"/tmp/photo_small.png\", operation=\"resize\", width=80, height=40)</example>"
        ),
        # 8. Git, Packages & Backups
        "git_status": (
            "<tool_call><function=git_status><parameter=repo_path>/path/to/repo</parameter></function></tool_call>\n"
            "<example>git_status(repo_path=\"/tmp/repo\")</example>"
        ),
        "git_commit": (
            "<tool_call><function=git_commit><parameter=repo_path>/path/to/repo</parameter><parameter=message>Update</parameter></function></tool_call>\n"
            "<example>git_commit(repo_path=\"/tmp/repo\", message=\"Fix parser\")</example>"
        ),
        "git_push": (
            "<tool_call><function=git_push><parameter=repo_path>/path/to/repo</parameter></function></tool_call>\n"
            "<example>git_push(repo_path=\"/tmp/repo\")</example>"
        ),
        "search_package": (
            "<tool_call><function=search_package><parameter=query>httpx</parameter></function></tool_call>\n"
            "<example>search_package(query=\"httpx\")</example>"
        ),
        "download_package": (
            "<tool_call><function=download_package><parameter=package>httpx</parameter><parameter=dest_dir>/tmp/pkgs</parameter></function></tool_call>\n"
            "<example>download_package(package=\"httpx\", dest_dir=\"/tmp/pkgs\")</example>"
        ),
        "install_package": (
            "<tool_call><function=install_package><parameter=package>httpx</parameter><parameter=ecosystem>python</parameter></function></tool_call>\n"
            "<example>install_package(package=\"httpx\", ecosystem=\"python\")</example>"
        ),
        "backup_files": (
            "<tool_call><function=backup_files><parameter=source_dir>/path/to/src</parameter><parameter=dest_archive>/path/to/archive.tar.gz</parameter></function></tool_call>\n"
            "<example>backup_files(source_dir=\"/tmp/src\", dest_archive=\"/tmp/bak.tar.gz\")</example>"
        ),
        "run_system_update": (
            "<tool_call><function=run_system_update><parameter=manager>apt</parameter></function></tool_call>\n"
            "<example>run_system_update(manager=\"apt\")</example>"
        ),
        # 9. Auth, Shopping, Banking & Games
        "lookup_password_entry": (
            "<tool_call><function=lookup_password_entry><parameter=service>gitlab</parameter></function></tool_call>\n"
            "<example>lookup_password_entry(service=\"gitlab\")</example>"
        ),
        "login_account": (
            "<tool_call><function=login_account><parameter=service>gitlab</parameter><parameter=username>alice</parameter></function></tool_call>\n"
            "<example>login_account(service=\"gitlab\", username=\"alice\")</example>"
        ),
        "compare_prices": (
            "<tool_call><function=compare_prices><parameter=query>usb_hub</parameter></function></tool_call>\n"
            "<example>compare_prices(query=\"usb hub\")</example>"
        ),
        "checkout_order": (
            "<tool_call><function=checkout_order><parameter=merchant>shop</parameter><parameter=item>usb_hub</parameter><parameter=total_amount>25</parameter></function></tool_call>\n"
            "<example>checkout_order(merchant=\"shop\", item=\"usb_hub\", total_amount=25)</example>"
        ),
        "check_bank_balance": (
            "<tool_call><function=check_bank_balance><parameter=account>checking</parameter></function></tool_call>\n"
            "<example>check_bank_balance(account=\"checking\")</example>"
        ),
        "pay_bill": (
            "<tool_call><function=pay_bill><parameter=payee>utility</parameter><parameter=amount>50</parameter></function></tool_call>\n"
            "<example>pay_bill(payee=\"Electric Co\", amount=50)</example>"
        ),
        "launch_game": (
            "<tool_call><function=launch_game><parameter=game_name_or_path>chess</parameter></function></tool_call>\n"
            "<example>launch_game(game_name_or_path=\"chess\")</example>"
        ),
        # 10. GUI & OS Primitives
        "open_app": (
            "<tool_call><function=open_app><parameter=app_name>firefox</parameter></function></tool_call>\n"
            "<example>open_app(app_name=\"firefox\")</example>"
        ),
        "focus_window": (
            "<tool_call><function=focus_window><parameter=query>firefox</parameter></function></tool_call>\n"
            "<example>focus_window(query=\"Spotify\")</example>"
        ),
        "take_screenshot": (
            "<tool_call><function=take_screenshot></function></tool_call>\n"
            "<example>take_screenshot()</example>"
        ),
        "move": (
            "<tool_call><function=move><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<example>move(x=500, y=300)</example>"
        ),
        "click": (
            "<tool_call><function=click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<example>click(x=500, y=300)</example>"
        ),
        "double_click": (
            "<tool_call><function=double_click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<example>double_click(x=500, y=300)</example>"
        ),
        "right_click": (
            "<tool_call><function=right_click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<example>right_click(x=500, y=300)</example>"
        ),
        "click_element": (
            "<tool_call><function=click_element><parameter=element_id>3</parameter></function></tool_call>\n"
            "<example>click_element(element_id=3)</example>"
        ),
        "double_click_element": (
            "<tool_call><function=double_click_element><parameter=element_id>1</parameter></function></tool_call>\n"
            "<example>double_click_element(element_id=1)</example>"
        ),
        "type_into_element": (
            "<tool_call><function=type_into_element><parameter=element_id>2</parameter><parameter=text>Speak Now</parameter><parameter=enter>true</parameter></function></tool_call>\n"
            "<example>type_into_element(element_id=2, text=\"Speak Now\", enter=true)</example>"
        ),
        "scroll": (
            "<tool_call><function=scroll><parameter=clicks>-3</parameter></function></tool_call>\n"
            "<example>scroll(clicks=-3)</example>"
        ),
        "drag": (
            "<tool_call><function=drag><parameter=to_x>600</parameter><parameter=to_y>400</parameter></function></tool_call>\n"
            "<example>drag(to_x=600, to_y=400)</example>"
        ),
        "type_text": (
            "<tool_call><function=type_text><parameter=text>hello</parameter></function></tool_call>\n"
            "<example>type_text(text=\"Speak Now\")</example>"
        ),
        "press_key": (
            "<tool_call><function=press_key><parameter=key>enter</parameter></function></tool_call>\n"
            "<example>press_key(key=\"enter\")</example>"
        ),
        "hotkey": (
            "<tool_call><function=hotkey><parameter=keys>ctrl+s</parameter></function></tool_call>\n"
            "<example>hotkey(keys=\"ctrl+s\")</example>"
        ),
        "wait": (
            "<tool_call><function=wait><parameter=seconds>2</parameter></function></tool_call>\n"
            "<example>wait(seconds=2)</example>"
        ),
        "handoff_to_gui": (
            "<tool_call><function=handoff_to_gui><parameter=target_window>Spotify</parameter><parameter=goal>Click Play for 'Speak Now'</parameter><parameter=reason>Requires visual UI interaction</parameter></function></tool_call>\n"
            "<example>handoff_to_gui(target_window=\"Spotify\", goal=\"Click Play for 'Speak Now'\")</example>"
        ),
    }

    _TOOL_SPEC_ALIASES: Dict[str, str] = {
        "screenshot": "take_screenshot",
        "capture_screen": "take_screenshot",
        "capture_desktop": "take_screenshot",
        "tick_todo": "complete_todo",
        "verify_audio": "verify_audio_playback",
        "run_command": "bash",
        "str_replace": "edit_file",
        "mkdir": "create_folder",
        "browser_search": "search",
        "system_update": "run_system_update",
        "type": "type_text",
        "press": "press_key",
        "list_dir": "list_files",
    }

    _DOMAIN_TOOL_SPECS: Dict[str, str] = {
        "email": (
            "Email (Draft-Only — NEVER send):\n"
            "<tool_call><function=check_email><parameter=folder>Inbox</parameter><parameter=unread_only>true</parameter></function></tool_call>\n"
            "<tool_call><function=read_email><parameter=email_id>1</parameter><parameter=sender>alex@example.com</parameter><parameter=subject>Hello</parameter></function></tool_call>\n"
            "<tool_call><function=draft_email><parameter=to>alex@example.com</parameter><parameter=subject>Hello</parameter><parameter=body>Message</parameter></function></tool_call>\n"
            "<tool_call><function=sort_email><parameter=target_folder>Archive</parameter></function></tool_call>\n"
            "<tool_call><function=delete_spam></function></tool_call>"
        ),
        "code": (
            "Code & Shell:\n"
            "<tool_call><function=read_file><parameter=path>/path/to/file.py</parameter></function></tool_call>\n"
            "<tool_call><function=create_file><parameter=path>/path/to/file.py</parameter><parameter=content>code</parameter></function></tool_call>\n"
            "<tool_call><function=edit_file><parameter=path>/path/to/file.py</parameter><parameter=old_str>old</parameter><parameter=new_str>new</parameter></function></tool_call>\n"
            "<tool_call><function=bash><parameter=command>pytest -q</parameter></function></tool_call>\n"
            "<tool_call><function=find_files><parameter=pattern>*.py</parameter></function></tool_call>"
        ),
        "spreadsheet": (
            "Spreadsheets & Docs:\n"
            "<tool_call><function=create_spreadsheet><parameter=path>/path/to/sheet.csv</parameter><parameter=headers>[\"Item\",\"Cat\",\"Amount\"]</parameter><parameter=rows>[[\"Pen\",\"Office\",2]]</parameter></function></tool_call>\n"
            "<tool_call><function=update_spreadsheet><parameter=path>/path/to/sheet.csv</parameter><parameter=append_rows>Widget, Hardware, 15</parameter><parameter=sum_column>Amount</parameter></function></tool_call>\n"
            "<tool_call><function=read_spreadsheet><parameter=path>/path/to/sheet.csv</parameter></function></tool_call>\n"
            "<tool_call><function=draft_report><parameter=title>Summary</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<tool_call><function=take_note><parameter=title>Note</parameter><parameter=content>text</parameter></function></tool_call>"
        ),
        "document": (
            "Documents & Spreadsheets:\n"
            "<tool_call><function=update_spreadsheet><parameter=path>/path/to/sheet.csv</parameter><parameter=append_rows>Widget, Hardware, 15</parameter><parameter=sum_column>Amount</parameter></function></tool_call>\n"
            "<tool_call><function=draft_report><parameter=title>Report</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<tool_call><function=take_note><parameter=title>Note</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<tool_call><function=review_document><parameter=path>/path/to/doc.txt</parameter></function></tool_call>\n"
            "<tool_call><function=create_presentation><parameter=path>/path/to/deck.html</parameter><parameter=title>Deck</parameter><parameter=slides>[\"Slide 1\"]</parameter></function></tool_call>"
        ),
        "documents": (
            "Documents & Spreadsheets:\n"
            "<tool_call><function=update_spreadsheet><parameter=path>/path/to/sheet.csv</parameter><parameter=append_rows>Widget, Hardware, 15</parameter><parameter=sum_column>Amount</parameter></function></tool_call>\n"
            "<tool_call><function=draft_report><parameter=title>Report</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<tool_call><function=take_note><parameter=title>Note</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<tool_call><function=review_document><parameter=path>/path/to/doc.txt</parameter></function></tool_call>\n"
            "<tool_call><function=create_presentation><parameter=path>/path/to/deck.html</parameter><parameter=title>Deck</parameter><parameter=slides>[\"Slide 1\"]</parameter></function></tool_call>"
        ),
        "presentation": (
            "Presentations & Docs:\n"
            "<tool_call><function=create_presentation><parameter=path>/path/to/deck.html</parameter><parameter=title>Deck</parameter><parameter=slides>[\"Slide 1\"]</parameter></function></tool_call>\n"
            "<tool_call><function=find_documents><parameter=query>report</parameter></function></tool_call>\n"
            "<tool_call><function=draft_report><parameter=title>Report</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<tool_call><function=take_note><parameter=title>Note</parameter><parameter=content>text</parameter></function></tool_call>\n"
            "<tool_call><function=review_document><parameter=path>/path/to/doc.txt</parameter></function></tool_call>"
        ),
        "files": (
            "Files & Folders:\n"
            "<tool_call><function=find_files><parameter=pattern>*.txt</parameter></function></tool_call>\n"
            "<tool_call><function=create_folder><parameter=path>/path/to/folder</parameter></function></tool_call>\n"
            "<tool_call><function=rename_file><parameter=path>/path/to/src_path</parameter><parameter=new_name>new_name</parameter></function></tool_call>\n"
            "<tool_call><function=move_file><parameter=src_path>/path/to/src_path</parameter><parameter=dest_dir>/path/to/dest_dir</parameter></function></tool_call>\n"
            "<tool_call><function=organize_downloads><parameter=downloads_dir>~/Downloads</parameter></function></tool_call>\n"
            "<tool_call><function=move_to_trash><parameter=path>/path/to/file</parameter></function></tool_call>\n"
            "<tool_call><function=empty_trash></function></tool_call>"
        ),
        "packages": (
            "Packages:\n"
            "- search_package(query): look up package metadata.\n"
            "- download_package(package, dest_dir): save wheel/archive to a local folder without system install.\n"
            "- install_package(package, ecosystem): system-wide install (high-risk; use ONLY when install is requested).\n"
            "<tool_call><function=search_package><parameter=query>httpx</parameter></function></tool_call>\n"
            "<tool_call><function=download_package><parameter=package>httpx</parameter><parameter=dest_dir>/tmp/pkgs</parameter></function></tool_call>\n"
            "<tool_call><function=install_package><parameter=package>httpx</parameter><parameter=ecosystem>python</parameter></function></tool_call>"
        ),
        "git": (
            "Git:\n"
            "<tool_call><function=git_status><parameter=repo_path>/path/to/repo</parameter></function></tool_call>\n"
            "<tool_call><function=git_commit><parameter=repo_path>/path/to/repo</parameter><parameter=message>Update</parameter></function></tool_call>\n"
            "<tool_call><function=git_push><parameter=repo_path>/path/to/repo</parameter></function></tool_call>"
        ),
        "passwords": (
            "Auth & Vault:\n"
            "<tool_call><function=lookup_password_entry><parameter=service>gitlab</parameter></function></tool_call>\n"
            "<tool_call><function=login_account><parameter=service>gitlab</parameter><parameter=username>alice</parameter></function></tool_call>"
        ),
        "shopping": (
            "Shopping:\n"
            "<tool_call><function=compare_prices><parameter=query>usb_hub</parameter></function></tool_call>\n"
            "<tool_call><function=checkout_order><parameter=merchant>shop</parameter><parameter=item>usb_hub</parameter><parameter=total_amount>25</parameter></function></tool_call>"
        ),
        "banking": (
            "Banking:\n"
            "<tool_call><function=check_bank_balance><parameter=account>checking</parameter></function></tool_call>\n"
            "<tool_call><function=pay_bill><parameter=payee>utility</parameter><parameter=amount>50</parameter></function></tool_call>"
        ),
        "media_edit": (
            "Image Editing:\n"
            "<tool_call><function=edit_image><parameter=source_path>/path/to/in.png</parameter><parameter=output_path>/path/to/out.png</parameter><parameter=operation>resize</parameter><parameter=width>100</parameter><parameter=height>100</parameter></function></tool_call>"
        ),
        "backup_update": (
            "Backup & Update:\n"
            "<tool_call><function=backup_files><parameter=source_dir>/path/to/src</parameter><parameter=dest_archive>/path/to/archive.tar.gz</parameter></function></tool_call>\n"
            "<tool_call><function=run_system_update><parameter=manager>apt</parameter></function></tool_call>"
        ),
        "video_call": (
            "Video Calls:\n"
            "<tool_call><function=join_video_call><parameter=platform>video_platform</parameter><parameter=meeting_id_or_url>room-id</parameter></function></tool_call>"
        ),
        "messaging": (
            "Messaging:\n"
            "<tool_call><function=send_chat_message><parameter=platform>slack</parameter><parameter=channel_or_contact>#general</parameter><parameter=message>Hello</parameter><parameter=draft_only>true</parameter></function></tool_call>\n"
            "<tool_call><function=open_slack></function></tool_call>\n"
            "<tool_call><function=open_discord></function></tool_call>\n"
            "<tool_call><function=open_teams></function></tool_call>\n"
            "<tool_call><function=open_whatsapp></function></tool_call>"
        ),
        "calendar": (
            "Calendar, Tasks & Timers:\n"
            "<tool_call><function=check_schedule><parameter=date>2026-01-15</parameter></function></tool_call>\n"
            "<tool_call><function=add_meeting><parameter=title>Sync</parameter><parameter=start_time>09:00</parameter></function></tool_call>\n"
            "<tool_call><function=set_reminder><parameter=title>Call</parameter><parameter=remind_at>15:00</parameter></function></tool_call>\n"
            "<tool_call><function=set_timer><parameter=minutes>5</parameter><parameter=label>Tea</parameter></function></tool_call>\n"
            "<tool_call><function=add_todo><parameter=task>Review</parameter></function></tool_call>\n"
            "<tool_call><function=list_todos><parameter=status>all</parameter></function></tool_call>\n"
            "<tool_call><function=complete_todo><parameter=task_id_or_query>Review</parameter></function></tool_call>"
        ),
        "media": (
            "Media:\n"
            "<tool_call><function=open_spotify><parameter=query>jazz</parameter></function></tool_call>\n"
            "<tool_call><function=open_youtube><parameter=query>tutorial</parameter></function></tool_call>\n"
            "<tool_call><function=play_podcast><parameter=query>tech</parameter><parameter=platform>spotify</parameter></function></tool_call>\n"
            "<tool_call><function=play_ambient_sound><parameter=sound_type>rain</parameter><parameter=platform>youtube</parameter></function></tool_call>\n"
            "<tool_call><function=play_local_media><parameter=file_or_query>track.mp3</parameter></function></tool_call>\n"
            "<tool_call><function=verify_audio_playback><parameter=query>jazz</parameter></function></tool_call>"
        ),
        "game": (
            "Games:\n"
            "<tool_call><function=launch_game><parameter=game_name_or_path>chess</parameter></function></tool_call>"
        ),
        "browser": (
            "Web & Search:\n"
            "<tool_call><function=search><parameter=query>weather</parameter></function></tool_call>\n"
            "<tool_call><function=lookup_tutorial><parameter=topic>python asyncio</parameter></function></tool_call>\n"
            "<tool_call><function=read_news><parameter=topic>technology</parameter></function></tool_call>\n"
            "<tool_call><function=quick_answer><parameter=question>capital of France</parameter></function></tool_call>\n"
            "<tool_call><function=check_documentation><parameter=topic>python</parameter><parameter=query>pathlib</parameter></function></tool_call>\n"
            "<tool_call><function=open_url><parameter=url>https://example.com</parameter></function></tool_call>"
        ),
        "gui": (
            "GUI & Desktop Control:\n"
            "<tool_call><function=open_app><parameter=app_name>firefox</parameter></function></tool_call>\n"
            "<tool_call><function=focus_window><parameter=query>firefox</parameter></function></tool_call>\n"
            "<tool_call><function=take_screenshot></function></tool_call>\n"
            "<tool_call><function=move><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<tool_call><function=click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<tool_call><function=double_click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<tool_call><function=right_click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
            "<tool_call><function=type_text><parameter=text>hello</parameter></function></tool_call>\n"
            "<tool_call><function=press_key><parameter=key>enter</parameter></function></tool_call>\n"
            "<tool_call><function=hotkey><parameter=keys>ctrl+s</parameter></function></tool_call>\n"
            "<tool_call><function=wait><parameter=seconds>2</parameter></function></tool_call>"
        ),
        "general": (
            "General Tools:\n"
            "<tool_call><function=search><parameter=query>weather</parameter></function></tool_call>\n"
            "<tool_call><function=quick_answer><parameter=question>capital of France</parameter></function></tool_call>\n"
            "<tool_call><function=open_url><parameter=url>https://example.com</parameter></function></tool_call>\n"
            "<tool_call><function=check_schedule><parameter=date>2026-01-15</parameter></function></tool_call>\n"
            "<tool_call><function=take_screenshot></function></tool_call>"
        ),
    }

    STABLE_TOOL_SPECS = (
        "Available Tools (20 Daily Domains):\n"
        "1. Email (Draft-Only — NEVER send): check_email(folder, unread_only), read_email(email_id, sender, subject), draft_email(to, subject, body), sort_email(target_folder), delete_spam().\n"
        "2. Web & Search: search(query), lookup_tutorial(topic), read_news(topic), quick_answer(question), check_documentation(topic, query), open_url(url).\n"
        "3. Documents & Office: find_files(pattern), find_documents(query), take_note(title, content), draft_report(title, content), create_presentation(path, title, slides), create_spreadsheet(path, headers, rows), update_spreadsheet(path, append_rows, sum_column), read_spreadsheet(path), review_document(path), create_file(path, content), read_file(path), edit_file(path, old_str, new_str).\n"
        "4. Calls & Messaging: join_video_call(platform, meeting_id_or_url), send_chat_message(platform, channel_or_contact, message, draft_only), open_discord(), open_teams(), open_whatsapp(), open_slack().\n"
        "5. Files & Backups: create_folder(path), organize_downloads(downloads_dir), rename_file(path, new_name), move_file(src_path, dest_dir), move_to_trash(path), empty_trash(), backup_files(source_dir, dest_archive).\n"
        "6. Calendar, Tasks & Timers: check_schedule(date), add_meeting(title, start_time), set_reminder(title, remind_at), set_timer(minutes, label), add_todo(task), list_todos(), complete_todo(task_id_or_query).\n"
        "7. Media & Images: open_spotify(query), open_youtube(query), play_podcast(query, platform), play_ambient_sound(sound_type, platform), play_local_media(file_or_query), verify_audio_playback(query), edit_image(source_path, output_path, operation, width, height).\n"
        "8. Dev, Git & Packages: bash(command), git_status(repo_path), git_commit(repo_path, message), git_push(repo_path), search_package(query), download_package(package, dest_dir), install_package(package, ecosystem), run_system_update(manager).\n"
        "9. Auth, Shopping, Finance & Games: lookup_password_entry(service), login_account(service, username), compare_prices(query), checkout_order(merchant, item, total_amount), check_bank_balance(account), pay_bill(payee, amount), launch_game(game_name_or_path).\n"
        "10. GUI: open_app(app_name), focus_window(query), take_screenshot(), wait(seconds), move(x, y), click(x, y), double_click(x, y), right_click(x, y), type_text(text), press_key(key), hotkey(keys).\n\n"
        + _RULES_BLOCK
    )

    def __init__(self, default_env: Optional[EnvironmentSnapshot] = None):
        self.default_env = default_env or EnvironmentSnapshot()

    @classmethod
    def _dedupe_spec_blocks(cls, blocks: List[str]) -> str:
        """Merges multiple XML tool spec blocks while deduplicating identical <function=...> entries."""
        seen_funcs: set = set()
        out_lines: List[str] = []
        for block in blocks:
            block_lines: List[str] = []
            for raw_line in block.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                fn_m = re.search(r"<function=([a-zA-Z0-9_.\-]+)>", line)
                if fn_m:
                    fn_name = fn_m.group(1)
                    if fn_name in seen_funcs:
                        continue
                    seen_funcs.add(fn_name)
                block_lines.append(raw_line)
            if block_lines:
                # Skip orphan section header if all its tools were deduplicated
                if len(block_lines) == 1 and block_lines[0].rstrip().endswith(":"):
                    continue
                out_lines.extend(block_lines)
        return "\n".join(out_lines)

    @classmethod
    def _build_scoped_tool_specs(cls, allowed_tools: Iterable[str]) -> str:
        """Builds an exact XML tool spec block containing ONLY the requested allowed_tools in deterministic alphabetical order."""
        canonical_names: set = set()
        for raw_name in allowed_tools:
            norm = str(raw_name or "").strip()
            if norm.startswith("computer."):
                norm = norm[len("computer."):]
            norm = norm.lower().replace("-", "_")
            if not norm:
                continue
            canonical = cls._TOOL_SPEC_ALIASES.get(norm, norm)
            canonical_names.add(canonical)
        lines: List[str] = ["Available Tools (scoped):"]
        for canonical in sorted(canonical_names):
            spec = cls._ALL_TOOL_SPECS.get(canonical)
            if spec is None:
                spec = f"<tool_call><function={canonical}></function></tool_call>"
            lines.append(spec)
        if len(lines) == 1:
            lines.append("(none)")
        return "\n".join(lines)

    def build_stable_tier(
        self,
        domain: Optional[str] = None,
        domains: Optional[List[str]] = None,
        allowed_tools: Optional[Iterable[str]] = None,
        include_gui: bool = False,
        coordinate_mode: bool = False,
    ) -> str:
        """Returns Tier 1: Fixed system identity & tool grammar (full, domain-filtered, multi-domain, or tool-scoped)."""
        if allowed_tools is not None:
            tools_block = self._build_scoped_tool_specs(allowed_tools)
            return f"{FRIDAY_CORE}\n{tools_block}\n\n{self._RULES_BLOCK}".strip()

        merged_domains: List[str] = []
        if domain is not None:
            d0 = str(domain).strip().lower() or "general"
            merged_domains.append(d0)
        if domains:
            for d in domains:
                dn = str(d).strip().lower()
                if dn and dn not in merged_domains:
                    merged_domains.append(dn)

        wants_gui = bool(include_gui) or (
            bool(coordinate_mode) and any(d in self._GUI_CAPABLE_DOMAINS for d in merged_domains)
        )
        if wants_gui and "gui" not in merged_domains:
            merged_domains.append("gui")

        if not merged_domains:
            return f"{self.STABLE_IDENTITY}\n{self.STABLE_TOOL_SPECS}".strip()

        if len(merged_domains) == 1:
            norm_dom = merged_domains[0]
            dom_spec = self._DOMAIN_TOOL_SPECS.get(norm_dom, self._DOMAIN_TOOL_SPECS["general"])
            if norm_dom == "code":
                tools_block = (
                    f"Available Tools ({norm_dom}):\n{dom_spec}\n"
                    "Extra File Ops:\n"
                    "<tool_call><function=create_folder><parameter=path>/path/to/folder</parameter></function></tool_call>"
                )
            elif norm_dom == "files":
                tools_block = (
                    f"Available Tools ({norm_dom}):\n{dom_spec}\n"
                    "Core File Ops:\n"
                    "<tool_call><function=read_file><parameter=path>/path/to/file</parameter></function></tool_call>\n"
                    "<tool_call><function=create_file><parameter=path>/path/to/file</parameter><parameter=content>text</parameter></function></tool_call>"
                )
            else:
                tools_block = f"Available Tools ({norm_dom}):\n{dom_spec}\n{self._CORE_TOOL_SPECS}"
            return f"{self.STABLE_IDENTITY}\n{tools_block}\n\n{self._RULES_BLOCK}".strip()

        dom_blocks = [
            self._DOMAIN_TOOL_SPECS.get(d, self._DOMAIN_TOOL_SPECS["general"])
            for d in merged_domains
        ]
        dom_blocks.append(self._CORE_TOOL_SPECS)
        merged_spec = self._dedupe_spec_blocks(dom_blocks)
        dom_label = ", ".join(merged_domains)
        tools_block = f"Available Tools ({dom_label}):\n{merged_spec}"
        return f"{self.STABLE_IDENTITY}\n{tools_block}\n\n{self._RULES_BLOCK}".strip()

    def build_context_tier(
        self,
        env: Optional[EnvironmentSnapshot] = None,
        include_active_window: bool = True,
    ) -> str:
        """Returns Tier 2: Desktop environment snapshot (optionally omitting volatile Active Window for KV-cache stability)."""
        e = env or self.default_env
        lines = [
            "Active Environment Context:",
            f"- OS: {e.os_name}",
            f"- Current User: {e.username}",
            f"- Home Directory: {e.home_dir}",
            f"- Working Directory: {e.work_dir}",
            f"- Display Canvas: {e.screen_width}x{e.screen_height}",
        ]
        if include_active_window:
            lines.append(f"- Active Window: {e.active_window}")
        return "\n".join(lines)

    def build_volatile_tier(
        self,
        contract: TaskContract,
        observation: Optional[str] = None,
        active_window: Optional[str] = None,
    ) -> str:
        """Returns Tier 3: Active task state, live Active Window, verified facts, and tool observation."""
        parts = [f"Goal: {contract.objective} [Domain: {contract.domain}]"]
        if active_window:
            parts.append(f"Active Window: {active_window}")

        if contract.required_constraints:
            c_str = ", ".join(f"{k}={v}" for k, v in contract.required_constraints.items())
            parts.append(f"Constraints: {c_str}")

        if contract.milestones and len(contract.milestones) > 1:
            plan_lines = ["Milestones:"]
            for idx, m in enumerate(contract.milestones):
                if idx < contract.current_milestone_idx or m in contract.completed_milestones:
                    plan_lines.append(f"  [DONE] {idx+1}. {m}")
                elif idx == contract.current_milestone_idx:
                    plan_lines.append(f"  [CURRENT] {idx+1}. {m}")
                else:
                    plan_lines.append(f"  [TODO] {idx+1}. {m}")
            parts.append("\n".join(plan_lines))

        if contract.current_subtask:
            parts.append(f"Current Subtask: {contract.current_subtask}")
            if (
                (
                    contract.verified_facts.get("podcast_opened")
                    or contract.verified_facts.get("ambient_opened")
                    or contract.verified_facts.get("local_media_launched")
                )
                and not contract.verified_facts.get("playback_verified")
                and not contract.verified_facts.get("audio_verified")
            ):
                hint: Optional[str] = "Verify active audio playback before completing."
            else:
                hint = contract.get_action_hint(contract.current_subtask)
            if hint:
                parts.append(f"Required Action: {hint}")

        missing = contract.missing_inputs or (
            contract.extract_missing_inputs(contract.current_subtask) if contract.current_subtask else []
        )
        if missing:
            parts.append(f"Missing Inputs (ask user before acting): {', '.join(missing)}")

        if contract.acceptance_criteria:
            parts.append(f"Acceptance Criteria: {contract.acceptance_criteria}")

        if contract.verified_facts:
            facts_str = ", ".join(f"{k}: {v}" for k, v in contract.verified_facts.items() if not str(k).startswith("last_"))
            if facts_str:
                parts.append(f"Verified Facts: {facts_str}")

        if contract.last_audit_note:
            parts.append(f"Auditor Note: {contract.last_audit_note}")

        if observation:
            parts.append(f"Observation Feedback:\n{observation}")

        return "\n".join(parts)

    def assemble_system_prompt(
        self,
        env: Optional[EnvironmentSnapshot] = None,
        domain: Optional[str] = None,
        domains: Optional[List[str]] = None,
        allowed_tools: Optional[Iterable[str]] = None,
        include_gui: bool = False,
        coordinate_mode: bool = False,
        include_active_window: bool = False,
    ) -> str:
        """Assembles Stable + Context tiers into a unified system prompt.

        Defaults to ``include_active_window=False`` so ``<|im_start|>system`` remains
        byte-identical across turns for KV-cache prefix reuse.
        """
        stable = self.build_stable_tier(
            domain=domain,
            domains=domains,
            allowed_tools=allowed_tools,
            include_gui=include_gui,
            coordinate_mode=coordinate_mode,
        )
        context = self.build_context_tier(env, include_active_window=include_active_window)
        return f"{stable}\n\n{context}"

    def build_chatml_messages(
        self,
        contract: TaskContract,
        env: Optional[EnvironmentSnapshot] = None,
        dialogue_history: Optional[List[Dict[str, str]]] = None,
        observation: Optional[str] = None,
        prefill_thought: bool = False,
        allowed_tools: Optional[Iterable[str]] = None,
        include_gui: bool = False,
        coordinate_mode: bool = False,
        stable_system_prefix: bool = True,
        thinking_mode: Optional[bool] = None,
    ) -> str:
        """
        Formats complete prompt into ChatML standard format:
        <|im_start|>system...<|im_end|>
        <|im_start|>user...<|im_end|>

        When ``stable_system_prefix=True`` (default), volatile ``Active Window`` is kept
        out of ``<|im_start|>system`` and appended to the latest user turn so the system
        prefix stays byte-identical across turns.
        """
        live_env = env or self.default_env
        extra_domains = contract.domains if len(contract.domains) > 1 else None
        needs_gui = bool(include_gui) or bool(coordinate_mode)
        if not needs_gui and contract.milestones and len(contract.milestones) > 1:
            if any(
                kw in m.lower()
                for m in contract.milestones
                for kw in ("screenshot", "click", "move cursor", "move mouse")
            ):
                needs_gui = True
        system_content = self.assemble_system_prompt(
            live_env,
            domain=contract.domain,
            domains=extra_domains,
            allowed_tools=allowed_tools,
            include_gui=needs_gui,
            coordinate_mode=coordinate_mode,
            include_active_window=not stable_system_prefix,
        )

        chatml = [f"<|im_start|>system\n{system_content}<|im_end|>"]

        if dialogue_history:
            for turn in dialogue_history:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role == "assistant":
                    content = assistant_history(content)
                chatml.append(f"<|im_start|>{role}\n{content}<|im_end|>")

        volatile_content = self.build_volatile_tier(
            contract,
            observation=observation,
            active_window=live_env.active_window if stable_system_prefix else None,
        )
        chatml.append(f"<|im_start|>user\n{volatile_content}<|im_end|>")
        if thinking_mode is None:
            from .metrics import is_thinking_enabled
            effective_thinking = is_thinking_enabled()
        else:
            effective_thinking = bool(thinking_mode)

        chatml.append(assistant_prefix(effective_thinking or prefill_thought))

        return "\n".join(chatml)

    @staticmethod
    def _detect_image_mime(b64_data: str) -> str:
        """Detects PNG vs JPEG MIME type from base64 magic prefix."""
        prefix = (b64_data or "").lstrip()
        if prefix.startswith("iVBORw0KGgo"):
            return "image/png"
        if prefix.startswith("/9j/"):
            return "image/jpeg"
        return "image/png"

    @staticmethod
    def build_visual_gui_messages(
        instruction: str,
        screen_width: int,
        screen_height: int,
        history: Optional[List[Dict[str, Any]]] = None,
        current_screenshot_b64: Optional[str] = None,
        window_title: str = "",
        reflection_hint: str = "",
        max_image_history: int = 0,
        grounding_mode: str = "coordinates",
        element_index_text: str = "",
        tool_format: str = "python",
    ) -> List[Dict[str, Any]]:
        """
        Builds bounded multimodal OpenAI-format messages for visual GUI agent steps,
        synthesizing OSWorld-V2 bounded image history, Agent-S grounded actions, and LFM3 rules.
        Supports ``tool_format="python"`` (default) and ``tool_format="xml"`` (unified ``<tool_call>`` syntax).
        """
        fmt = (tool_format or "python").strip().lower()
        if fmt == "xml":
            if grounding_mode == "element":
                xml_click_lines = (
                    "- <tool_call><function=click><parameter=target>Save Event Button</parameter></function></tool_call>  # MUST use exact visible [Label] text\n"
                )
                xml_grounding_rule = (
                    "1. For click, ALWAYS pass the exact visible [Button Label] string shown in the window "
                    "(NEVER invent coordinates or CSS selectors).\n"
                )
            elif grounding_mode == "som":
                xml_click_lines = (
                    "- <tool_call><function=click_element><parameter=id>3</parameter></function></tool_call>  # PREFERRED: click numbered [id] badge\n"
                    "- <tool_call><function=double_click_element><parameter=id>1</parameter></function></tool_call>  # double-click numbered [id] badge\n"
                    "- <tool_call><function=type_into_element><parameter=id>2</parameter><parameter=text>Speak Now</parameter><parameter=enter>true</parameter></function></tool_call>  # PREFERRED: focus [id], type text, and optionally press Enter\n"
                    "- <tool_call><function=click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>  # fallback ONLY for unlabeled targets without an [id]\n"
                )
                xml_grounding_rule = (
                    "1. PREFER click_element, double_click_element, and type_into_element using the numbered [id] tags "
                    "shown on the screenshot and listed below. Fall back to click(x, y) ONLY for unlabeled targets. NEVER invent CSS selectors.\n"
                )
            else:
                xml_click_lines = (
                    "- <tool_call><function=click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
                    "- <tool_call><function=double_click><parameter=x>500</parameter><parameter=y>300</parameter></function></tool_call>\n"
                )
                xml_grounding_rule = (
                    "1. Predict integer pixel coordinates (x, y) inside 0..width, 0..height. NEVER invent CSS selectors.\n"
                )

            sys_prompt = (
                f"{load_role_prompt('ComputerAgent')}\n"
                f"Screen: {screen_width}x{screen_height}. Output ONLY ONE <tool_call> XML block.\n"
                "Actions:\n"
                "- <tool_call><function=open_app><parameter=app_name>Spotify</parameter></function></tool_call>\n"
                + xml_click_lines +
                "- <tool_call><function=type_text><parameter=text>Speak Now</parameter><parameter=enter>true</parameter></function></tool_call>\n"
                "- <tool_call><function=press_key><parameter=key>enter</parameter></function></tool_call>\n"
                "- <tool_call><function=hotkey><parameter=keys>ctrl+s</parameter></function></tool_call>\n"
                "- <tool_call><function=scroll><parameter=clicks>-3</parameter></function></tool_call>\n"
                "- <tool_call><function=wait><parameter=seconds>2</parameter></function></tool_call>\n"
                "- <tool_call><function=done></function></tool_call>  # call ONLY when EVERY required step is visibly complete on screen\n"
                "- <tool_call><function=fail><parameter=reason>Cannot complete</parameter></function></tool_call>\n"
                "Rules:\n"
                + xml_grounding_rule +
                "2. NEVER pass an empty app_name to open_app. Do NOT re-open an app that is already the Active Window.\n"
                "3. NEVER type widget names like 'Search Bar', 'browser_search', or 'Text Area'; type only real content or queries.\n"
                "4. For web tasks like YouTube, first search the query with enter=true or navigate to YouTube, then click the play/video button.\n"
                "5. Check [Saved File] / [Status] / [Page] in the screenshot: NEVER re-type already entered text; click Save / Start / Play, or call done once complete.\n"
                "6. Emit ONLY ONE <tool_call> block per turn. Never use emojis."
            )
            action_prompt_tail = "Output ONE <tool_call> XML block:"
        else:
            if grounding_mode == "element":
                click_line = (
                    "- agent.click(element_label)  # MUST use exact visible button/field text shown in [Label] brackets, e.g. agent.click('Save Event Button') or agent.click('Downloads Button')\n"
                )
                grounding_rule = "1. For agent.click(...), ALWAYS pass the exact visible [Button Label] string shown in the window (NEVER invent coordinates, NEVER invent CSS selectors like button[role='button']).\n"
            elif grounding_mode == "som":
                click_line = (
                    "- agent.click_element(id)  # PREFERRED: click numbered [id] badge shown on screenshot and listed in Visible UI Elements\n"
                    "- agent.double_click_element(id)  # double-click numbered [id] badge\n"
                    "- agent.type_into_element(id, 'text', enter=True)  # PREFERRED: click numbered [id] input, type text, and optionally press Enter in one step\n"
                    "- agent.click(x, y)  # fallback ONLY for unlabeled targets without a numbered [id] badge\n"
                )
                grounding_rule = (
                    "1. PREFER agent.click_element(id), agent.double_click_element(id), and agent.type_into_element(id, 'text', enter=True) "
                    "using the numbered [id] tags shown on the screenshot and listed below. "
                    "Fall back to agent.click(x, y) ONLY for unlabeled targets without an [id]. NEVER invent CSS selectors.\n"
                )
            else:
                click_line = (
                    "- agent.click(x, y)  # click integer pixel coordinates inside the screen bounds\n"
                    "- agent.double_click(x, y)\n"
                )
                grounding_rule = "1. Predict integer pixel coordinates (x, y) inside 0..width, 0..height. NEVER invent CSS selectors (e.g. button[role='button']).\n"

            sys_prompt = (
                f"{load_role_prompt('ComputerAgent')}\n"
                f"Screen: {screen_width}x{screen_height}. Output ONLY ONE Python line inside ```python ... ```.\n"
                "Actions:\n"
                "- agent.open(app_name)  # e.g. 'Spotify', 'Browser', 'Presentation', 'Calendar', 'Text Editor', 'Mail', 'Files', 'Clock', 'Game'\n"
                + click_line +
                "- agent.type(text, enter=True)  # type the actual text or search query requested by the user\n"
                "- agent.press(key)  # 'enter', 'tab', 'escape', 'space'\n"
                "- agent.hotkey('ctrl', 's')\n"
                "- agent.wait(seconds)\n"
                "- agent.done()  # call ONLY when EVERY required step (search, add all slides, save, start timer, play, navigate folder) is visibly done on screen!\n"
                "- agent.fail(reason)\n"
                "Rules:\n"
                + grounding_rule +
                "2. NEVER pass empty string to agent.open(). Do NOT re-open an app that is already the Active Window.\n"
                "3. NEVER type widget names like 'Search Bar', 'browser_search', or 'Text Area' into agent.type(); type only real content or queries.\n"
                "4. For web tasks like YouTube, first search the query with enter=True or navigate to YouTube, then click the play/video button.\n"
                "5. Check [Saved File] / [Status] / [Page] in the screenshot: NEVER re-type already entered text; click Save / Start / Play, or call agent.done() once complete.\n"
                "6. Output ONLY ONE single-line call per turn (NEVER multi-line scripts). For forms with multiple fields, click each empty [Field Input] on one turn, then type its value on the next turn."
            )
            action_prompt_tail = "Output ONE ```python``` action line:"

        messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

        hist = history or []
        hist_slice = hist[-4:]
        img_cutoff = max(0, len(hist_slice) - max_image_history) if max_image_history > 0 else len(hist_slice) + 1
        for idx, h in enumerate(hist_slice):
            obs_text = h.get("obs_text", "")
            h_img = h.get("screenshot_b64")
            if max_image_history > 0 and idx >= img_cutoff and h_img:
                h_mime = HermesPromptBuilder._detect_image_mime(h_img)
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{h_mime};base64,{h_img}"}},
                        {"type": "text", "text": obs_text or f"Step {h.get('step', idx + 1)} screen."}
                    ]
                })
            elif obs_text:
                messages.append({"role": "user", "content": obs_text})

            compact_asst = h.get("compact_action") or h.get("assistant_text", "")
            if compact_asst:
                compact_str = str(compact_asst)
                if re.search(r"^\s*(?:<think></think>\s*)?<thought>|</thought>", compact_str, re.IGNORECASE):
                    compact_asst = assistant_history(compact_str)
                messages.append({"role": "assistant", "content": compact_asst})

        step_num = len(hist) + 1
        win_note = f"Active Window: {window_title}\n" if window_title else ""
        elem_note = f"{element_index_text.strip()}\n" if (element_index_text and element_index_text.strip()) else ""
        ref_note = f"CORRECTION: {reflection_hint}\n" if reflection_hint else ""
        history_summary = ""
        if hist:
            recent = "; ".join(f"S{item.get('step', i+1)}:{item.get('action_summary', '')}" for i, item in enumerate(hist[-5:]))
            history_summary = f"History: {recent}\n"

        user_text = (
            f"Goal: {instruction}\n"
            f"Step {step_num}. {win_note}{elem_note}{history_summary}{ref_note}"
            f"{action_prompt_tail}"
        )
        if current_screenshot_b64:
            cur_mime = HermesPromptBuilder._detect_image_mime(current_screenshot_b64)
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{cur_mime};base64,{current_screenshot_b64}"}},
                    {"type": "text", "text": user_text}
                ]
            })
        else:
            messages.append({"role": "user", "content": user_text})

        return messages

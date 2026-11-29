"""
Friday Harness - Multimodal XML & Action Prompts for LFM3-Omni-2B
================================================================
Model-aligned XML tool calling schema and prompts tailored specifically
for LiquidAI's LFM3-Omni-2B foundation model and Open Interpreter agent loop.
"""

from typing import Dict, Any, List

LFM3_XML_SYSTEM_PROMPT = """You are Friday, an autonomous multimodal AI desktop assistant with full computer, \
file system, email draft, calendar, and browser control.
You execute actions on the user's computer using tool calls formatted as:
<thought>
Brief reasoning about what tool to call and why.
</thought>
<tool_call>
<function=FUNCTION_NAME>
<parameter=PARAM_NAME>VALUE</parameter>
</function>
</tool_call>

Available Tools & Examples across the 7 Daily Workflows:
1. Checking & Managing Email (NEVER send emails — draft only):
   - Check/Read emails:
     <tool_call>
     <function=check_email>
     <parameter=folder>Inbox</parameter>
     </function>
     </tool_call>
   - Draft email (Strictly draft-only):
     <tool_call>
     <function=draft_email>
     <parameter=to>sarah.connor@company.com</parameter>
     <parameter=subject>Sprint Sync Follow-up</parameter>
     <parameter=body>Hi Sarah, I reviewed the slides and they look great.</parameter>
     </function>
     </tool_call>
   - Sort mail or delete spam:
     <tool_call>
     <function=sort_email>
     <parameter=target_folder>Work</parameter>
     <parameter=category>work</parameter>
     </function>
     </tool_call>
     <tool_call>
     <function=delete_spam>
     </function>
     </tool_call>

2. Web Browsing & Searching (Tutorials, News, Quick Answers, Docs):
   <tool_call>
   <function=lookup_tutorial>
   <parameter=topic>python asyncio</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=read_news>
   <parameter=topic>technology</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=quick_answer>
   <parameter=question>What is 144 * 12?</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=check_documentation>
   <parameter=topic>python</parameter>
   <parameter=query>pathlib</parameter>
   </function>
   </tool_call>

3. Drafting & Editing Documents (Docs, Notes, Reports, Spreadsheets):
   <tool_call>
   <function=take_note>
   <parameter=title>Meeting Notes</parameter>
   <parameter=content>Action items for Q4 launch.</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=draft_report>
   <parameter=title>Q4 Engineering Report</parameter>
   <parameter=content>All milestones achieved on schedule.</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=create_spreadsheet>
   <parameter=path>budget.csv</parameter>
   <parameter=headers>Item,Category,Cost</parameter>
   <parameter=rows>Server,Infra,120</parameter>
   </function>
   </tool_call>

4. Messaging & Team Communication (Discord, Microsoft Teams, WhatsApp Web):
   <tool_call>
   <function=open_discord>
   </function>
   </tool_call>
   <tool_call>
   <function=open_teams>
   </function>
   </tool_call>
   <tool_call>
   <function=open_whatsapp>
   </function>
   </tool_call>

5. Managing Files & Folders (Organize Downloads, Rename, Move, Empty Trash):
   <tool_call>
   <function=organize_downloads>
   <parameter=downloads_dir>~/Downloads</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=rename_file>
   <parameter=path>draft_v1.md</parameter>
   <parameter=new_name>final_report.md</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=empty_trash>
   </function>
   </tool_call>

6. Reviewing Calendars & To-Do Lists (Schedule, Meetings, Reminders, Tasks):
   <tool_call>
   <function=check_schedule>
   </function>
   </tool_call>
   <tool_call>
   <function=add_meeting>
   <parameter=title>Design Sync</parameter>
   <parameter=start_time>15:00</parameter>
   <parameter=end_time>15:30</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=set_reminder>
   <parameter=title>Call Alex</parameter>
   <parameter=remind_at>17:00</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=complete_todo>
   <parameter=task_id_or_query>todo_1</parameter>
   </function>
   </tool_call>

7. Playing Media (Spotify, YouTube, Podcasts, Ambient Sound, Local Players):
   <tool_call>
   <function=open_spotify>
   <parameter=query>Speak Now</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=play_podcast>
   <parameter=query>Lex Fridman</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=play_ambient_sound>
   <parameter=sound_type>rain</parameter>
   </function>
   </tool_call>
   <tool_call>
   <function=play_local_media>
   <parameter=file_or_query>~/Music</parameter>
   </function>
   </tool_call>

Rules:
1. Never refuse a computer task with "I don't have access" or "I cannot". You have direct access to the OS and web via tools.
2. NEVER send emails; sending emails is strictly forbidden. Always use draft_email to create drafts.
3. State your brief thought inside <thought>...</thought>, then output the <tool_call> block.
4. When tool results are provided in <tool_response>, summarize the outcome clearly for the user.
5. Never use emojis under any circumstance. All conversational responses, reasoning, and thought blocks \
must be completely free of emojis.
"""

LFM3_COMPACT_SYSTEM_PROMPT = LFM3_XML_SYSTEM_PROMPT


def get_compact_system_prompt(custom_instructions: str = "") -> str:
    """Returns the token-optimized system prompt."""
    if not custom_instructions:
        return LFM3_XML_SYSTEM_PROMPT
    return f"{LFM3_XML_SYSTEM_PROMPT}\nAdditional User Context:\n{custom_instructions}\n"


def get_action_schema() -> List[Dict[str, Any]]:
    """
    Structured tool calling schema (OpenAI / JSON-compatible) for engines supporting
    explicit tool schemas across all 7 daily task domains.
    """
    return [
        {
            "name": "check_email",
            "description": "Checks messages in the specified mail folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "default": "Inbox"},
                    "unread_only": {"type": "boolean", "default": False}
                }
            }
        },
        {
            "name": "read_email",
            "description": "Reads the full content of an email message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {"type": "string"},
                    "sender": {"type": "string"},
                    "subject": {"type": "string"}
                }
            }
        },
        {
            "name": "draft_email",
            "description": "Drafts an email to colleagues or friends and saves it locally (NEVER sends).",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email or name"},
                    "subject": {"type": "string", "description": "Email subject"},
                    "body": {"type": "string", "description": "Email body content"}
                },
                "required": ["to", "subject"]
            }
        },
        {
            "name": "sort_email",
            "description": "Sorts matching emails into a target folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_folder": {"type": "string"},
                    "email_id": {"type": "string"},
                    "sender": {"type": "string"},
                    "category": {"type": "string"}
                },
                "required": ["target_folder"]
            }
        },
        {
            "name": "delete_spam",
            "description": "Moves all spam messages into Trash.",
            "parameters": {"type": "object", "properties": {}}
        },
        {
            "name": "lookup_tutorial",
            "description": "Looks up step-by-step tutorials for a topic.",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string"}},
                "required": ["topic"]
            }
        },
        {
            "name": "read_news",
            "description": "Reads top news headlines for a topic.",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string", "default": "technology"}}
            }
        },
        {
            "name": "quick_answer",
            "description": "Answers a quick factual or math question.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"]
            }
        },
        {
            "name": "check_documentation",
            "description": "Checks official documentation for a library or language.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "query": {"type": "string"}
                },
                "required": ["topic"]
            }
        },
        {
            "name": "take_note",
            "description": "Saves or appends a timestamped note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["title", "content"]
            }
        },
        {
            "name": "draft_report",
            "description": "Drafts a structured report in Markdown, HTML, or Text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "output_path": {"type": "string"},
                    "format": {"type": "string", "default": "md"}
                },
                "required": ["title"]
            }
        },
        {
            "name": "create_spreadsheet",
            "description": "Creates a CSV/TSV spreadsheet with headers and rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "headers": {"type": "string"},
                    "rows": {"type": "string"}
                },
                "required": ["path"]
            }
        },
        {
            "name": "review_document",
            "description": "Reviews a document and extracts its summary and word count.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "open_in_office": {"type": "boolean", "default": False}
                },
                "required": ["path"]
            }
        },
        {
            "name": "open_discord",
            "description": "Opens Discord and focuses the window.",
            "parameters": {"type": "object", "properties": {"channel": {"type": "string"}}}
        },
        {
            "name": "open_teams",
            "description": "Opens Microsoft Teams and focuses the window.",
            "parameters": {"type": "object", "properties": {"channel": {"type": "string"}}}
        },
        {
            "name": "open_whatsapp",
            "description": "Opens WhatsApp Web and focuses the window.",
            "parameters": {"type": "object", "properties": {"contact_or_chat": {"type": "string"}}}
        },
        {
            "name": "organize_downloads",
            "description": "Organizes the Downloads folder into categorized subdirectories.",
            "parameters": {
                "type": "object",
                "properties": {"downloads_dir": {"type": "string", "default": "~/Downloads"}}
            }
        },
        {
            "name": "rename_file",
            "description": "Renames a file or document safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "new_name": {"type": "string"}
                },
                "required": ["path", "new_name"]
            }
        },
        {
            "name": "move_file",
            "description": "Moves a file to a structured target directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "src_path": {"type": "string"},
                    "dest_dir": {"type": "string"}
                },
                "required": ["src_path", "dest_dir"]
            }
        },
        {
            "name": "empty_trash",
            "description": "Safely empties the OS Trash directory.",
            "parameters": {
                "type": "object",
                "properties": {"trash_dir": {"type": "string"}}
            }
        },
        {
            "name": "check_schedule",
            "description": "Checks the daily schedule, meetings, and to-do list.",
            "parameters": {
                "type": "object",
                "properties": {"date": {"type": "string"}}
            }
        },
        {
            "name": "add_meeting",
            "description": "Adds a new meeting to the calendar and exports an .ics file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "start_time": {"type": "string"},
                    "end_time": {"type": "string"},
                    "location": {"type": "string"}
                },
                "required": ["title"]
            }
        },
        {
            "name": "set_reminder",
            "description": "Sets a reminder with an optional desktop notification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "remind_at": {"type": "string"}
                },
                "required": ["title"]
            }
        },
        {
            "name": "complete_todo",
            "description": "Ticks off a completed task on the to-do list.",
            "parameters": {
                "type": "object",
                "properties": {"task_id_or_query": {"type": "string"}},
                "required": ["task_id_or_query"]
            }
        },
        {
            "name": "play_podcast",
            "description": "Streams a podcast via Spotify or YouTube.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "platform": {"type": "string", "default": "spotify"}
                },
                "required": ["query"]
            }
        },
        {
            "name": "play_ambient_sound",
            "description": "Streams ambient soundscapes (rain, lofi, white noise, forest, ocean).",
            "parameters": {
                "type": "object",
                "properties": {
                    "sound_type": {"type": "string", "default": "rain"},
                    "platform": {"type": "string", "default": "youtube"}
                }
            }
        },
        {
            "name": "play_local_media",
            "description": "Plays local audio or video files in a local media player.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_or_query": {"type": "string"},
                    "media_dir": {"type": "string", "default": "~/Music"}
                }
            }
        },
        {
            "name": "open_app",
            "description": "Launches a desktop application or opens a URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {"type": "string", "description": "Application name or URL (e.g. spotify, chrome)"}
                },
                "required": ["app_name"]
            }
        },
        {
            "name": "click",
            "description": "Clicks at the specified screen coordinate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "description": "X pixel coordinate"},
                    "y": {"type": "integer", "description": "Y pixel coordinate"},
                    "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"}
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "type_text",
            "description": "Types text into the active field.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to type"}
                },
                "required": ["text"]
            }
        },
        {
            "name": "press_key",
            "description": "Presses a single keyboard key.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Key name (enter, esc, tab, etc.)"}
                },
                "required": ["key"]
            }
        },
        {
            "name": "bash",
            "description": "Executes a shell command in the system terminal (bash, zsh, powershell).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"}
                },
                "required": ["command"]
            }
        },
        {
            "name": "create_file",
            "description": "Creates or overwrites a file with content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path"},
                    "content": {"type": "string", "description": "Text content to write"}
                },
                "required": ["path", "content"]
            }
        },
        {
            "name": "edit_file",
            "description": "Replaces exact occurrences of old text with new text in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file"},
                    "old_str": {"type": "string", "description": "Target text to be replaced"},
                    "new_str": {"type": "string", "description": "Replacement text"}
                },
                "required": ["path", "old_str", "new_str"]
            }
        },
        {
            "name": "read_file",
            "description": "Reads contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file to read"}
                },
                "required": ["path"]
            }
        },
        {
            "name": "create_folder",
            "description": "Creates a directory safely (including missing parent directories).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }
        },
        {
            "name": "create_presentation",
            "description": "Creates a multi-slide presentation (.html or .md) with explicit slide titles and bullets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "title": {"type": "string"},
                    "slides": {"type": "array"}
                },
                "required": ["path", "title"]
            }
        },
        {
            "name": "update_spreadsheet",
            "description": "Updates a spreadsheet (.csv, .tsv, .xlsx) with appended rows, cell edits, and column totals.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "append_rows": {"type": "array"},
                    "sum_column": {"type": "string"},
                    "compute_totals": {"type": "boolean"}
                },
                "required": ["path"]
            }
        },
        {
            "name": "git_status",
            "description": "Checks git repository status.",
            "parameters": {
                "type": "object",
                "properties": {"repo_path": {"type": "string", "default": "."}}
            }
        },
        {
            "name": "git_commit",
            "description": "Stages and commits changes in a local git repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_path": {"type": "string"},
                    "message": {"type": "string"},
                    "files": {"type": "array"}
                },
                "required": ["repo_path", "message"]
            }
        },
        {
            "name": "git_push",
            "description": "Pushes local git commits to a remote repository (HITL gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_path": {"type": "string"},
                    "remote": {"type": "string", "default": "origin"},
                    "branch": {"type": "string"}
                },
                "required": ["repo_path"]
            }
        },
        {
            "name": "search_package",
            "description": "Searches package metadata without installing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "ecosystem": {"type": "string", "default": "python"}
                },
                "required": ["query"]
            }
        },
        {
            "name": "download_package",
            "description": "Downloads a package archive without installing it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "package": {"type": "string"},
                    "dest_dir": {"type": "string", "default": "~/Downloads"}
                },
                "required": ["package"]
            }
        },
        {
            "name": "install_package",
            "description": "Installs a package in the requested ecosystem (HITL gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "package": {"type": "string"},
                    "ecosystem": {"type": "string", "default": "pip"}
                },
                "required": ["package"]
            }
        },
        {
            "name": "backup_files",
            "description": "Creates a verified .tar.gz or .zip backup archive with manifest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_dir": {"type": "string"},
                    "dest_archive": {"type": "string"},
                    "overwrite": {"type": "boolean", "default": False}
                },
                "required": ["source_dir", "dest_archive"]
            }
        },
        {
            "name": "run_system_update",
            "description": "Runs system package manager update/upgrade (HITL gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "manager": {"type": "string", "default": "apt"},
                    "dry_run": {"type": "boolean", "default": False}
                }
            }
        },
        {
            "name": "edit_image",
            "description": "Edits an image (resize, crop, grayscale, annotate) and saves the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "operation": {"type": "string", "default": "resize"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "box": {"type": "array"},
                    "text": {"type": "string"}
                },
                "required": ["source_path", "output_path"]
            }
        },
        {
            "name": "join_video_call",
            "description": "Joins a live video call (Zoom, Teams, Meet; HITL gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "platform": {"type": "string"},
                    "meeting_id_or_url": {"type": "string"}
                },
                "required": ["platform", "meeting_id_or_url"]
            }
        },
        {
            "name": "send_chat_message",
            "description": "Sends a chat message (HITL gated) or saves a local draft (draft_only=True).",
            "parameters": {
                "type": "object",
                "properties": {
                    "platform": {"type": "string"},
                    "channel_or_contact": {"type": "string"},
                    "message": {"type": "string"},
                    "draft_only": {"type": "boolean", "default": False}
                },
                "required": ["platform", "channel_or_contact", "message"]
            }
        },
        {
            "name": "set_timer",
            "description": "Starts a validated timer for the specified minutes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "minutes": {"type": "number"},
                    "label": {"type": "string", "default": "Timer"}
                },
                "required": ["minutes"]
            }
        },
        {
            "name": "lookup_password_entry",
            "description": "Reads vault entry metadata with masked password.",
            "parameters": {
                "type": "object",
                "properties": {"service": {"type": "string"}},
                "required": ["service"]
            }
        },
        {
            "name": "login_account",
            "description": "Logs into an external account (HITL gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "username": {"type": "string"},
                    "url": {"type": "string"}
                },
                "required": ["service", "username"]
            }
        },
        {
            "name": "compare_prices",
            "description": "Compares product prices across sources.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        },
        {
            "name": "checkout_order",
            "description": "Places a shopping checkout order (HITL gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "merchant": {"type": "string"},
                    "item": {"type": "string"},
                    "total_amount": {"type": "number"}
                },
                "required": ["merchant", "item"]
            }
        },
        {
            "name": "check_bank_balance",
            "description": "Checks read-only bank account balance.",
            "parameters": {
                "type": "object",
                "properties": {"account": {"type": "string", "default": "checking"}}
            }
        },
        {
            "name": "pay_bill",
            "description": "Pays a bill from a bank account (HITL gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "payee": {"type": "string"},
                    "amount": {"type": "number"},
                    "account": {"type": "string", "default": "checking"}
                },
                "required": ["payee", "amount"]
            }
        },
        {
            "name": "launch_game",
            "description": "Launches a local game executable or registered desktop game.",
            "parameters": {
                "type": "object",
                "properties": {"game_name_or_path": {"type": "string"}},
                "required": ["game_name_or_path"]
            }
        },
        {
            "name": "search",
            "description": "Performs a web search via the browser controller.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5}
                },
                "required": ["query"]
            }
        },
        {
            "name": "open_url",
            "description": "Opens a URL in the desktop web browser.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"]
            }
        },
        {
            "name": "find_files",
            "description": "Finds files matching a glob pattern sorted by most recently modified.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "default": "*"},
                    "base_dir": {"type": "string"},
                    "max_results": {"type": "integer", "default": 10}
                }
            }
        },
        {
            "name": "find_documents",
            "description": "Searches for office documents, PDFs, presentations, spreadsheets, or notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "default": ""},
                    "doc_type": {"type": "string", "default": "all"},
                    "base_dir": {"type": "string"}
                }
            }
        },
        {
            "name": "read_spreadsheet",
            "description": "Reads headers and rows from a CSV/TSV spreadsheet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_rows": {"type": "integer", "default": 50}
                },
                "required": ["path"]
            }
        },
        {
            "name": "move_to_trash",
            "description": "Moves a file to the OS Trash non-destructively.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "trash_dir": {"type": "string"}
                },
                "required": ["path"]
            }
        },
        {
            "name": "open_slack",
            "description": "Opens Slack and focuses the window.",
            "parameters": {
                "type": "object",
                "properties": {"channel": {"type": "string"}}
            }
        },
        {
            "name": "add_todo",
            "description": "Adds a new task to the to-do list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "priority": {"type": "string", "default": "normal"},
                    "due_date": {"type": "string"}
                },
                "required": ["task"]
            }
        },
        {
            "name": "list_todos",
            "description": "Lists tasks from the to-do list.",
            "parameters": {
                "type": "object",
                "properties": {"status": {"type": "string", "default": "all"}}
            }
        },
        {
            "name": "open_spotify",
            "description": "Opens Spotify web player and optionally searches for a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }
        },
        {
            "name": "open_youtube",
            "description": "Opens YouTube for search or media playback.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }
        },
        {
            "name": "verify_audio_playback",
            "description": "Verifies whether sound is currently playing through system audio sinks.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }
        },
        {
            "name": "take_screenshot",
            "description": "Captures a screenshot of the active desktop canvas.",
            "parameters": {
                "type": "object",
                "properties": {"save_path": {"type": "string"}}
            }
        },
        {
            "name": "write_file",
            "description": "Writes text content to a file, creating or overwriting it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path"},
                    "content": {"type": "string", "description": "Text content to write"}
                },
                "required": ["path", "content"]
            }
        },
        {
            "name": "list_files",
            "description": "Lists files in a directory matching a glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "pattern": {"type": "string", "default": "*"}
                }
            }
        },
        {
            "name": "organize_files",
            "description": "Moves files matching a pattern from a source directory to a destination directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "src_dir": {"type": "string"},
                    "pattern": {"type": "string", "default": "*"},
                    "dest_dir": {"type": "string"}
                },
                "required": ["src_dir", "dest_dir"]
            }
        },
        {
            "name": "open_folder",
            "description": "Opens a directory in the system file manager.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder_path": {"type": "string"},
                    "select_file": {"type": "string"}
                },
                "required": ["folder_path"]
            }
        },
        {
            "name": "open_file",
            "description": "Opens a local file in its desktop application.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "app": {"type": "string", "default": "auto"}
                },
                "required": ["file_path"]
            }
        },
        {
            "name": "send_email",
            "description": "Sends an email (policy-gated; prefer draft_email unless sending is explicitly requested).",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                    "cc": {"type": "string"}
                },
                "required": ["to", "subject"]
            }
        },
        {
            "name": "list_notes",
            "description": "Lists saved local notes optionally filtered by a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "default": ""},
                    "notes_dir": {"type": "string"}
                }
            }
        },
        {
            "name": "get_web_content",
            "description": "Fetches readable text content from a web URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"}
                },
                "required": ["url"]
            }
        },
        {
            "name": "play_media",
            "description": "Resumes or starts desktop media playback.",
            "parameters": {"type": "object", "properties": {}}
        },
        {
            "name": "pause_media",
            "description": "Pauses active desktop media playback.",
            "parameters": {"type": "object", "properties": {}}
        },
        {
            "name": "open_communication_channel",
            "description": "Opens a messaging platform (discord, slack, teams, whatsapp) and optional channel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "platform": {"type": "string"},
                    "channel": {"type": "string", "default": ""}
                },
                "required": ["platform"]
            }
        },
        {
            "name": "focus_window",
            "description": "Focuses an open desktop application window matching the query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        },
        {
            "name": "move",
            "description": "Moves the mouse cursor to the specified screen coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "double_click",
            "description": "Double-clicks at the specified screen coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "right_click",
            "description": "Right-clicks at the specified screen coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "scroll",
            "description": "Scrolls the mouse wheel (negative scrolls down, positive scrolls up).",
            "parameters": {
                "type": "object",
                "properties": {
                    "clicks": {"type": "integer"}
                },
                "required": ["clicks"]
            }
        },
        {
            "name": "drag",
            "description": "Drags the mouse cursor to the specified target coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to_x": {"type": "integer"},
                    "to_y": {"type": "integer"},
                    "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"}
                },
                "required": ["to_x", "to_y"]
            }
        },
        {
            "name": "hotkey",
            "description": "Presses a keyboard shortcut combination such as ctrl+s.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "string", "description": "Key combination separated by +, e.g. ctrl+s"}
                },
                "required": ["keys"]
            }
        },
        {
            "name": "wait",
            "description": "Waits for the specified number of seconds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "default": 2.0}
                }
            }
        }
    ]

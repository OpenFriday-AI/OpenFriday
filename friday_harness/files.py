"""
Friday Harness - File System Operations & Folder Organization Module
====================================================================
Provides robust, safe file and directory operations:
- create / write file
- read file (with line and byte bounding to protect 2B model context)
- edit / string replace
- append to file
- list directory contents
- organize_downloads (auto-categorizes Downloads into structured directories)
- rename_file (safe renaming with collision protection)
- move_file (moves files into structured directories)
- move_to_trash & empty_trash (safe XDG Trash management without destructive rm -rf)
"""

import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from .os_control import OsController
from .safety import SafetyPolicy


DOWNLOAD_CATEGORY_MAP: Dict[str, List[str]] = {
    "Documents": [".pdf", ".doc", ".docx", ".odt", ".txt", ".md", ".rtf", ".tex", ".epub"],
    "Presentations": [".pptx", ".ppt", ".odp", ".key"],
    "Spreadsheets": [".csv", ".tsv", ".xlsx", ".xls", ".ods"],
    "Images": [".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".ico", ".tiff"],
    "Audio": [".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"],
    "Video": [".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv"],
    "Archives": [".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"],
    "Code": [".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml", ".sh", ".cpp", ".c", ".rs", ".go"],
    "Installers": [".deb", ".rpm", ".appimage", ".exe", ".msi", ".dmg", ".pkg", ".flatpakref"],
}


class FileController:
    """Manages file reading, writing, editing, listing, organizing, renaming, moving, and trash."""

    def __init__(
        self,
        max_read_bytes: int = 15000,
        max_read_lines: int = 300,
        os_controller: Optional[Any] = None,
        allowed_root: Optional[str] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
    ):
        self.max_read_bytes = max_read_bytes
        self.max_read_lines = max_read_lines
        self.os = os_controller
        self.allowed_root = Path(allowed_root).expanduser().resolve() if allowed_root else None
        self.safety_policy = safety_policy
        self.human_hook = human_hook

    def _authorize_op(self, tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.safety_policy is None:
            return None
        decision = self.safety_policy.authorize(tool_name, args, human_hook=self.human_hook)
        if not decision.allowed:
            return {
                "success": False,
                "action": tool_name,
                "error": decision.reason,
                "blocked_by_policy": decision.blocked_by_policy,
                "requires_confirmation": decision.requires_confirmation,
                "risk_tier": decision.tier.value,
            }
        return None

    def _is_within_allowed_root(self, target: Path) -> bool:
        """Returns True if allowed_root is unset or target resolves inside allowed_root."""
        if self.allowed_root is None:
            return True
        try:
            resolved = target.resolve()
            return resolved == self.allowed_root or resolved.is_relative_to(self.allowed_root)
        except OSError:
            return False

    @staticmethod
    def _resolve_collision_safe_path(dest_dir: Path, filename: str) -> Path:
        """Returns a non-colliding destination path inside dest_dir."""
        candidate = dest_dir / filename
        if not candidate.exists():
            return candidate
        stem = candidate.stem
        suffix = candidate.suffix
        counter = 1
        while True:
            alt = dest_dir / f"{stem}_{counter}{suffix}"
            if not alt.exists():
                return alt
            counter += 1

    def write(self, path: str, content: str, overwrite: bool = True) -> Dict[str, Any]:
        """
        Creates or overwrites a file with the given content.
        Parent directories are created automatically.
        """
        denied = self._authorize_op("write_file", {"path": path, "overwrite": overwrite})
        if denied is not None:
            return denied
        try:
            target = Path(path).expanduser().resolve()
            if target.exists() and not overwrite:
                return {
                    "success": False,
                    "error": f"File '{target}' already exists and overwrite=False."
                }

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return {
                "success": True,
                "path": str(target),
                "bytes_written": len(content.encode("utf-8")),
                "message": f"Successfully wrote {len(content)} characters to {target}."
            }
        except Exception as e:
            return {"success": False, "path": path, "error": str(e)}

    def create(self, path: str, content: str = "") -> Dict[str, Any]:
        """Alias for write(path, content)."""
        return self.write(path=path, content=content, overwrite=True)

    def append(self, path: str, content: str) -> Dict[str, Any]:
        """Appends text to the end of an existing file (or creates it)."""
        denied = self._authorize_op("append_file", {"path": path})
        if denied is not None:
            return denied
        try:
            target = Path(path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a", encoding="utf-8") as f:
                f.write(content)
            return {
                "success": True,
                "path": str(target),
                "bytes_appended": len(content.encode("utf-8")),
                "message": f"Successfully appended to {target}."
            }
        except Exception as e:
            return {"success": False, "path": path, "error": str(e)}

    def read(
        self,
        path: str,
        start_line: int = 1,
        end_line: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Reads lines from a file with bounded output to protect model context.
        """
        try:
            target = Path(path).expanduser().resolve()
            if not target.exists():
                return {"success": False, "path": path, "error": f"File '{target}' not found."}
            if target.is_dir():
                return {"success": False, "path": path, "error": f"'{target}' is a directory, not a file."}

            with open(target, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()

            total_lines = len(lines)
            s_idx = max(0, start_line - 1)
            e_idx = min(total_lines, end_line) if end_line else min(total_lines, s_idx + self.max_read_lines)

            selected_lines = lines[s_idx:e_idx]
            content = "".join(selected_lines)

            truncated = False
            if len(content.encode("utf-8")) > self.max_read_bytes:
                content = content[:self.max_read_bytes] + "\n... [Output truncated to preserve model context] ..."
                truncated = True

            return {
                "success": True,
                "path": str(target),
                "total_lines": total_lines,
                "start_line": s_idx + 1,
                "end_line": e_idx,
                "truncated": truncated,
                "content": content
            }
        except Exception as e:
            return {"success": False, "path": path, "error": str(e)}

    def edit(self, path: str, old_str: str, new_str: str) -> Dict[str, Any]:
        """
        Replaces exact occurrences of old_str with new_str inside target file.
        """
        denied = self._authorize_op("edit_file", {"path": path})
        if denied is not None:
            return denied
        try:
            target = Path(path).expanduser().resolve()
            if not target.exists():
                return {"success": False, "path": path, "error": f"File '{target}' not found."}

            text = target.read_text(encoding="utf-8")
            if old_str not in text:
                return {
                    "success": False,
                    "path": str(target),
                    "error": f"Target string to replace was not found in '{target}'."
                }

            count = text.count(old_str)
            updated = text.replace(old_str, new_str)
            target.write_text(updated, encoding="utf-8")

            return {
                "success": True,
                "path": str(target),
                "replacements_made": count,
                "message": f"Successfully replaced {count} occurrence(s) in {target}."
            }
        except Exception as e:
            return {"success": False, "path": path, "error": str(e)}

    def list_dir(self, path: str = ".", pattern: str = "*") -> Dict[str, Any]:
        """Lists files and folders inside the given directory matching optional glob pattern."""
        try:
            target = Path(path).expanduser().resolve()
            if not target.exists() or not target.is_dir():
                return {"success": False, "path": path, "error": f"Directory '{target}' does not exist."}

            items = []
            iterator = target.glob(pattern) if pattern and pattern != "*" else target.iterdir()
            for item in sorted(iterator):
                items.append({
                    "name": item.name,
                    "type": "directory" if item.is_dir() else "file",
                    "size_bytes": item.stat().st_size if item.is_file() else 0
                })

            return {"success": True, "path": str(target), "entries": items[:100]}
        except Exception as e:
            return {"success": False, "path": path, "error": str(e)}

    def rename(self, path: str, new_name: str, overwrite: bool = False) -> Dict[str, Any]:
        """
        Safely renames a document, file, or folder.
        If new_name is a bare filename, renames within the same parent folder.
        """
        if not (path or "").strip():
            return {"success": False, "action": "rename_file", "error": "path is required and cannot be empty."}
        if not (new_name or "").strip():
            return {"success": False, "action": "rename_file", "error": "new_name is required and cannot be empty."}
        denied = self._authorize_op(
            "rename_file",
            {"path": path, "dest_path": new_name, "new_name": new_name, "overwrite": overwrite},
        )
        if denied is not None:
            return denied
        try:
            src = Path(path).expanduser()
            if not src.is_absolute() and not src.exists():
                for candidate_root in (Path.home() / "Desktop", Path.home() / "Documents", Path.home() / "Downloads"):
                    if (candidate_root / src).exists():
                        src = candidate_root / src
                        break
            src = src.resolve()
            if not src.exists():
                return {"success": False, "action": "rename_file", "path": str(src), "error": f"Source '{src}' does not exist."}

            new_p = Path(new_name).expanduser()
            if not new_p.is_absolute() and "/" not in new_name and "\\" not in new_name:
                dest = src.parent / new_name
            else:
                dest = new_p.resolve()

            if dest.exists() and not overwrite:
                return {
                    "success": False,
                    "action": "rename_file",
                    "error": f"Destination '{dest}' already exists and overwrite=False."
                }

            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
            folder_opened = False
            if self.os and not OsController.is_headless() and hasattr(self.os, "open_folder"):
                folder_opened = bool(self.os.open_folder(str(dest.parent), select_file=str(dest)))
            return {
                "success": True,
                "action": "rename_file",
                "old_path": str(src),
                "new_path": str(dest),
                "folder_path": str(dest.parent),
                "folder_opened": folder_opened,
                "message": f"Renamed '{src.name}' to '{dest.name}' ({dest})."
            }
        except Exception as e:
            return {"success": False, "action": "rename_file", "error": str(e)}

    def move(self, src_path: str, dest_dir_or_path: str, overwrite: bool = False) -> Dict[str, Any]:
        """
        Moves a file into a structured target directory or explicit destination path.
        """
        denied = self._authorize_op(
            "move_file",
            {"src_path": src_path, "dest_dir": dest_dir_or_path, "overwrite": overwrite},
        )
        if denied is not None:
            return denied
        try:
            src = Path(src_path).expanduser()
            if not src.is_absolute() and not src.exists():
                for candidate_root in (Path.home() / "Downloads", Path.home() / "Desktop", Path.home() / "Documents"):
                    if (candidate_root / src).exists():
                        src = candidate_root / src
                        break
            src = src.resolve()
            if not src.exists():
                return {"success": False, "action": "move_file", "error": f"Source '{src}' not found."}

            dest_raw = Path(dest_dir_or_path).expanduser().resolve()
            # Determine if dest_raw is a directory or a file path
            if dest_raw.is_dir() or not dest_raw.suffix or dest_dir_or_path.endswith(("/", "\\")):
                dest_raw.mkdir(parents=True, exist_ok=True)
                target = dest_raw / src.name if overwrite else self._resolve_collision_safe_path(dest_raw, src.name)
            else:
                dest_raw.parent.mkdir(parents=True, exist_ok=True)
                if dest_raw.exists() and not overwrite:
                    target = self._resolve_collision_safe_path(dest_raw.parent, dest_raw.name)
                else:
                    target = dest_raw

            shutil.move(str(src), str(target))
            folder_opened = False
            if self.os and not OsController.is_headless() and hasattr(self.os, "open_folder"):
                folder_opened = bool(self.os.open_folder(str(target.parent), select_file=str(target)))
            return {
                "success": True,
                "action": "move_file",
                "src_path": str(src),
                "dest_path": str(target),
                "folder_path": str(target.parent),
                "folder_opened": folder_opened,
                "message": f"Moved '{src.name}' to '{target}'."
            }
        except Exception as e:
            return {"success": False, "action": "move_file", "error": str(e)}

    def create_folder(self, path: str) -> Dict[str, Any]:
        """Safely creates a directory (including missing parents) within allowed_root."""
        try:
            raw = Path(path).expanduser()
            if raw.is_symlink():
                return {"success": False, "action": "create_folder", "error": f"Refusing symlink folder target '{raw}'."}
            target = raw.resolve()
            if not self._is_within_allowed_root(target):
                return {"success": False, "action": "create_folder", "error": f"Path '{target}' escapes allowed root."}
            target.mkdir(parents=True, exist_ok=True)
            return {
                "success": True,
                "action": "create_folder",
                "path": str(target),
                "message": f"Created folder '{target}'."
            }
        except Exception as e:
            return {"success": False, "action": "create_folder", "path": path, "error": str(e)}

    def rename_file(self, path: str, new_name: str, overwrite: bool = False) -> Dict[str, Any]:
        """Alias for rename()."""
        return self.rename(path=path, new_name=new_name, overwrite=overwrite)

    def move_file(self, src_path: str, dest_dir_or_path: str, overwrite: bool = False) -> Dict[str, Any]:
        """Alias for move()."""
        return self.move(src_path=src_path, dest_dir_or_path=dest_dir_or_path, overwrite=overwrite)

    @staticmethod
    def _classify_extension(ext: str) -> str:
        low_ext = ext.lower()
        for category, extensions in DOWNLOAD_CATEGORY_MAP.items():
            if low_ext in extensions:
                return category
        return "Other"

    def organize_downloads(self, downloads_dir: str = "~/Downloads") -> Dict[str, Any]:
        """
        Organizes loose files in the Downloads folder (or target directory) into
        structured category subdirectories (Documents, Spreadsheets, Images, Archives, Audio, Video, Code, etc.).
        """
        try:
            target_dir = Path(downloads_dir).expanduser().resolve()
            if not target_dir.exists() or not target_dir.is_dir():
                return {
                    "success": False,
                    "action": "organize_downloads",
                    "error": f"Directory '{target_dir}' does not exist."
                }

            categories_moved: Dict[str, List[str]] = {}
            moved_files: List[Dict[str, str]] = []

            for item in sorted(target_dir.iterdir()):
                if not item.is_file() or item.name.startswith("."):
                    continue
                category = self._classify_extension(item.suffix)
                cat_dir = target_dir / category
                cat_dir.mkdir(parents=True, exist_ok=True)

                dest_file = self._resolve_collision_safe_path(cat_dir, item.name)
                shutil.move(str(item), str(dest_file))

                categories_moved.setdefault(category, []).append(dest_file.name)
                moved_files.append({
                    "file": item.name,
                    "category": category,
                    "destination": str(dest_file)
                })

            cat_summary = ", ".join(f"{cat}: {len(files)}" for cat, files in categories_moved.items())
            folder_opened = False
            if self.os and not OsController.is_headless() and hasattr(self.os, "open_folder"):
                folder_opened = bool(self.os.open_folder(str(target_dir)))
            return {
                "success": True,
                "action": "organize_downloads",
                "directory": str(target_dir),
                "folder_opened": folder_opened,
                "moved_count": len(moved_files),
                "categories": categories_moved,
                "moved_files": moved_files,
                "message": (
                    f"Organized {len(moved_files)} file(s) in {target_dir} ({cat_summary})."
                    if moved_files
                    else f"No loose files needed organizing in {target_dir}."
                )
            }
        except Exception as e:
            return {"success": False, "action": "organize_downloads", "error": str(e)}

    def move_to_trash(self, path: str, trash_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Non-destructively moves a file to the XDG Trash directory instead of deleting it permanently.
        """
        try:
            src = Path(path).expanduser().resolve()
            if not src.exists():
                return {"success": False, "action": "move_to_trash", "error": f"File '{src}' does not exist."}

            if trash_dir:
                trash_root = Path(trash_dir).expanduser().resolve()
            else:
                trash_root = Path.home() / ".local" / "share" / "Trash"
                try:
                    trash_root.mkdir(parents=True, exist_ok=True)
                except OSError:
                    trash_root = Path("/tmp/friday_harness/Trash")
            files_dir = trash_root / "files"
            info_dir = trash_root / "info"
            files_dir.mkdir(parents=True, exist_ok=True)
            info_dir.mkdir(parents=True, exist_ok=True)

            dest = self._resolve_collision_safe_path(files_dir, src.name)
            shutil.move(str(src), str(dest))

            # Write XDG .trashinfo metadata
            info_file = info_dir / f"{dest.name}.trashinfo"
            now_iso = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
            info_content = f"[Trash Info]\nPath={src}\nDeletionDate={now_iso}\n"
            info_file.write_text(info_content, encoding="utf-8")

            folder_opened = False
            if self.os and not OsController.is_headless() and hasattr(self.os, "open_folder"):
                folder_opened = bool(self.os.open_folder(str(files_dir), select_file=str(dest)))

            return {
                "success": True,
                "action": "move_to_trash",
                "original_path": str(src),
                "trash_path": str(dest),
                "folder_opened": folder_opened,
                "message": f"Moved '{src.name}' to Trash ({dest})."
            }
        except Exception as e:
            return {"success": False, "action": "move_to_trash", "error": str(e)}

    def empty_trash(self, trash_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Safely empties the user's Trash folder by unlinking individual files inside the verified
        Trash directory (never following symlinks or running recursive shell rm -rf commands).
        """
        denied = self._authorize_op("empty_trash", {"trash_dir": trash_dir})
        if denied is not None:
            return denied
        try:
            if trash_dir:
                raw_trash = Path(trash_dir).expanduser()
                if raw_trash.is_symlink():
                    return {
                        "success": False,
                        "action": "empty_trash",
                        "error": f"Safety guard: Trash directory '{raw_trash}' cannot be a symlink."
                    }
                trash_root = raw_trash.resolve()
            else:
                raw_trash = Path.home() / ".local" / "share" / "Trash"
                if raw_trash.is_symlink():
                    return {
                        "success": False,
                        "action": "empty_trash",
                        "error": f"Safety guard: Trash directory '{raw_trash}' cannot be a symlink."
                    }
                trash_root = raw_trash
                try:
                    trash_root.mkdir(parents=True, exist_ok=True)
                except OSError:
                    trash_root = Path("/tmp/friday_harness/Trash")
                trash_root = trash_root.resolve()

            # Safety guard: require non-root, non-home, Trash-named path within allowed_root
            home_resolved = Path.home().resolve()
            if (
                trash_root.parent == trash_root
                or trash_root == home_resolved
                or "trash" not in str(trash_root).lower()
            ):
                return {
                    "success": False,
                    "action": "empty_trash",
                    "error": f"Safety guard: '{trash_root}' is not a valid non-root Trash directory."
                }
            if not self._is_within_allowed_root(trash_root):
                return {
                    "success": False,
                    "action": "empty_trash",
                    "error": f"Safety guard: '{trash_root}' is outside allowed root."
                }

            candidate_files = trash_root / "files"
            if candidate_files.is_symlink():
                return {
                    "success": False,
                    "action": "empty_trash",
                    "error": f"Safety guard: '{candidate_files}' cannot be a symlink."
                }
            files_dir = candidate_files if candidate_files.exists() else trash_root
            if files_dir.is_symlink() or not files_dir.resolve().is_relative_to(trash_root):
                return {
                    "success": False,
                    "action": "empty_trash",
                    "error": f"Safety guard: '{files_dir}' failed Trash containment check."
                }
            files_dir.mkdir(parents=True, exist_ok=True)
            info_dir = trash_root / "info"

            removed_count = 0
            bytes_freed = 0
            removed_names: List[str] = []

            def _clear_directory_safely(d: Path, record_names: bool = False):
                nonlocal removed_count, bytes_freed
                if not d.exists() or d.is_symlink() or not d.is_dir():
                    return
                d_resolved = d.resolve()
                if not d_resolved.is_relative_to(trash_root):
                    return
                # Walk bottom-up without following symlinks
                for root, dirs, files in os.walk(d, topdown=False, followlinks=False):
                    root_p = Path(root)
                    if root_p.is_symlink() or not root_p.resolve().is_relative_to(d_resolved):
                        continue
                    for fname in files:
                        fp = root_p / fname
                        try:
                            if fp.is_symlink():
                                # Never follow symlinks; only remove the link itself if inside d_resolved
                                if not fp.parent.resolve().is_relative_to(d_resolved):
                                    continue
                                sz = fp.lstat().st_size
                                fp.unlink()
                            else:
                                if not fp.resolve().is_relative_to(d_resolved):
                                    continue
                                sz = fp.lstat().st_size
                                fp.unlink()
                            if record_names:
                                removed_count += 1
                                bytes_freed += sz
                                removed_names.append(fname)
                        except Exception:
                            pass
                    for dname in dirs:
                        dp = root_p / dname
                        try:
                            if dp.is_symlink():
                                continue
                            if dp.resolve().is_relative_to(d_resolved):
                                dp.rmdir()
                        except Exception:
                            pass

            _clear_directory_safely(files_dir, record_names=True)
            if info_dir.exists() and not info_dir.is_symlink() and info_dir != files_dir:
                _clear_directory_safely(info_dir, record_names=False)

            folder_opened = False
            if self.os and not OsController.is_headless() and hasattr(self.os, "open_folder"):
                folder_opened = bool(self.os.open_folder(str(files_dir)))

            return {
                "success": True,
                "action": "empty_trash",
                "trash_dir": str(trash_root),
                "folder_opened": folder_opened,
                "removed_count": removed_count,
                "bytes_freed": bytes_freed,
                "removed_files": removed_names[:50],
                "message": f"Emptied Trash ({removed_count} item(s) removed, {bytes_freed} bytes freed)."
            }
        except Exception as e:
            return {"success": False, "action": "empty_trash", "error": str(e)}

"""
Friday Harness - Document, Note, Report & Spreadsheet Module
============================================================
Covers daily document workflows:
- Looking for documents across office and text formats
- Taking and organizing timestamped notes
- Drafting structured reports (Markdown, HTML, Text)
- Creating and reading spreadsheets (CSV / TSV / Office Calc compatible)
- Reviewing shared documents (text/XML extraction + office suite launch)
"""

import ast
import csv
import html
import io
import json
import os
import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

from .os_control import OsController


DOCUMENT_EXTENSIONS: Dict[str, List[str]] = {
    "all": [
        "*.docx", "*.doc", "*.odt", "*.pdf", "*.pptx", "*.ppt", "*.odp",
        "*.xlsx", "*.xls", "*.ods", "*.csv", "*.tsv", "*.md", "*.txt", "*.html", "*.rtf"
    ],
    "presentation": ["*.pptx", "*.ppt", "*.odp", "*presentation*.html", "*slides*.html"],
    "spreadsheet": ["*.xlsx", "*.xls", "*.ods", "*.csv", "*.tsv"],
    "report": ["*.docx", "*.doc", "*.odt", "*.pdf", "*.md", "*.txt", "*.html"],
    "word": ["*.docx", "*.doc", "*.odt", "*.rtf"],
    "pdf": ["*.pdf"],
    "note": ["*.md", "*.txt"],
}


class DocumentController:
    """
    Handles document discovery, note-taking, report drafting, spreadsheet creation,
    and shared document review.
    """

    def __init__(
        self,
        default_docs_dir: Optional[str] = None,
        default_notes_dir: Optional[str] = None,
        os_controller: Optional[Any] = None
    ):
        home = Path.home()
        if default_docs_dir:
            self.default_docs_dir = Path(default_docs_dir).expanduser().resolve()
        else:
            cand_docs = home / "Documents" if (home / "Documents").exists() else (home / "Desktop")
            if not os.access(cand_docs, os.W_OK):
                cand_docs = Path(tempfile.gettempdir()) / "friday_harness" / "documents"
            self.default_docs_dir = cand_docs
        self.default_notes_dir = (
            Path(default_notes_dir).expanduser().resolve()
            if default_notes_dir
            else (self.default_docs_dir / "Notes")
        )
        self.os = os_controller

    def find_documents(
        self,
        query: str = "",
        doc_type: str = "all",
        base_dir: str = "~",
        max_results: int = 10
    ) -> Dict[str, Any]:
        """
        Searches for office documents, PDFs, presentations, spreadsheets, or notes
        sorted by most recently modified.
        """
        clean_q = query.strip().lower()
        clean_type = doc_type.strip().lower() or "all"

        # Infer doc_type if query mentions presentation, spreadsheet, etc.
        if clean_type == "all":
            if any(k in clean_q for k in ("powerpoint", "pptx", "presentation", "slide")):
                clean_type = "presentation"
                for w in ("powerpoint", "pptx", "presentation", "slides", "slide"):
                    clean_q = clean_q.replace(w, "").strip()
            elif any(k in clean_q for k in ("excel", "spreadsheet", "xlsx", "csv")):
                clean_type = "spreadsheet"
                for w in ("excel", "spreadsheet", "xlsx", "csv"):
                    clean_q = clean_q.replace(w, "").strip()
            elif "pdf" in clean_q:
                clean_type = "pdf"
                clean_q = clean_q.replace("pdf", "").strip()

        patterns = DOCUMENT_EXTENSIONS.get(clean_type, DOCUMENT_EXTENSIONS["all"])
        root = Path(base_dir).expanduser().resolve()
        search_roots = (
            [root / "Desktop", root / "Documents", root / "Downloads", root / "Projects", root]
            if root == Path.home()
            else [root]
        )

        seen = set()
        matches = []
        for s_root in search_roots:
            if not s_root.is_dir():
                continue
            for pat in patterns:
                try:
                    for p in s_root.rglob(pat):
                        if p.is_file() and str(p) not in seen:
                            if any(part.startswith(".") or part in ("node_modules", "__pycache__", "test_venv", ".venv") for part in p.parts):
                                continue
                            if clean_q and clean_q not in p.name.lower():
                                continue
                            seen.add(str(p))
                            try:
                                matches.append((p.stat().st_mtime, str(p)))
                            except Exception:
                                pass
                except Exception:
                    continue

        matches.sort(key=lambda x: x[0], reverse=True)
        top_files = [p for _, p in matches[:max_results]]

        folder_opened = False
        if top_files and self.os and not OsController.is_headless() and hasattr(self.os, "open_folder"):
            latest_p = Path(top_files[0])
            folder_opened = bool(self.os.open_folder(str(latest_p.parent), select_file=str(latest_p)))

        return {
            "success": True,
            "action": "find_documents",
            "query": query,
            "doc_type": clean_type,
            "count": len(top_files),
            "files": top_files,
            "latest": top_files[0] if top_files else None,
            "folder_opened": folder_opened,
            "summary": (
                f"Found {len(top_files)} document(s) (type={clean_type}). Latest: {top_files[0]}"
                if top_files
                else f"No documents found matching query='{query}' (type={clean_type})."
            )
        }

    def take_note(
        self,
        title: str,
        content: str,
        tags: Optional[Union[List[str], str]] = None,
        notes_dir: Optional[str] = None,
        append_if_exists: bool = True
    ) -> Dict[str, Any]:
        """
        Saves or appends a structured note in Markdown format.
        """
        clean_title = (title or "Quick Note").strip()
        clean_content = (content or "").strip()
        target_dir = Path(notes_dir).expanduser().resolve() if notes_dir else self.default_notes_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", clean_title.lower()).strip("_") or "note"
        note_path = target_dir / f"{slug}.md"
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        tag_list: List[str] = []
        if isinstance(tags, str) and tags.strip():
            tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        elif isinstance(tags, list):
            tag_list = [str(t).strip() for t in tags if str(t).strip()]

        tags_line = f"\nTags: {', '.join(f'#{t}' for t in tag_list)}" if tag_list else ""

        if note_path.exists() and append_if_exists:
            entry = f"\n\n## Update ({now_str}){tags_line}\n\n{clean_content}\n"
            with open(note_path, "a", encoding="utf-8") as f:
                f.write(entry)
        else:
            header = f"# {clean_title}\nCreated: {now_str}{tags_line}\n\n{clean_content}\n"
            note_path.write_text(header, encoding="utf-8")

        size_bytes = note_path.stat().st_size
        app_opened = False
        if self.os and not OsController.is_headless():
            if hasattr(self.os, "open_folder"):
                self.os.open_folder(str(target_dir), select_file=str(note_path))
            if hasattr(self.os, "open_file"):
                app_opened = bool(self.os.open_file(str(note_path)))

        return {
            "success": True,
            "action": "take_note",
            "title": clean_title,
            "path": str(note_path),
            "folder_path": str(target_dir),
            "app_opened": app_opened,
            "size_bytes": size_bytes,
            "tags": tag_list,
            "message": f"Saved note '{clean_title}' to {note_path} ({size_bytes} bytes)."
        }

    def list_notes(self, query: str = "", notes_dir: Optional[str] = None) -> Dict[str, Any]:
        """Lists saved notes in the notes directory."""
        target_dir = Path(notes_dir).expanduser().resolve() if notes_dir else self.default_notes_dir
        if not target_dir.exists():
            return {"success": True, "action": "list_notes", "count": 0, "notes": []}

        clean_q = query.strip().lower()
        notes = []
        for p in sorted(target_dir.glob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True):
            text = p.read_text(encoding="utf-8", errors="replace")
            if clean_q and clean_q not in p.name.lower() and clean_q not in text.lower():
                continue
            notes.append({
                "title": p.stem.replace("_", " ").title(),
                "path": str(p),
                "preview": text[:240].strip()
            })

        return {
            "success": True,
            "action": "list_notes",
            "count": len(notes),
            "notes": notes,
            "summary": f"Found {len(notes)} note(s)."
        }

    def draft_report(
        self,
        title: str,
        content: str = "",
        sections: Optional[Union[Dict[str, str], List[Dict[str, str]], str]] = None,
        output_path: Optional[str] = None,
        format: str = "md"
    ) -> Dict[str, Any]:
        """
        Drafts a structured report in Markdown (.md), HTML (.html), or plain text (.txt).
        """
        clean_title = (title or "Status Report").strip()
        fmt = (format or "md").strip().lower().lstrip(".")
        if output_path:
            out_p = Path(output_path).expanduser()
            if not out_p.is_absolute():
                out_p = self.default_docs_dir / out_p
            if out_p.suffix:
                fmt = out_p.suffix.lower().lstrip(".")
        else:
            slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", clean_title.lower()).strip("_") or "report"
            ext = fmt if fmt in ("md", "html", "txt") else "md"
            self.default_docs_dir.mkdir(parents=True, exist_ok=True)
            out_p = self.default_docs_dir / f"{slug}.{ext}"

        out_p = out_p.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        now_date = datetime.now().strftime("%Y-%m-%d")

        # Parse sections if provided
        parsed_sections: List[tuple] = []
        if isinstance(sections, dict):
            parsed_sections = list(sections.items())
        elif isinstance(sections, list):
            for idx, item in enumerate(sections, 1):
                if isinstance(item, dict):
                    h = item.get("heading") or item.get("title") or f"Section {idx}"
                    b = item.get("body") or item.get("content") or ""
                    parsed_sections.append((h, b))
                else:
                    parsed_sections.append((f"Section {idx}", str(item)))
        elif isinstance(sections, str) and sections.strip():
            try:
                j_sec = json.loads(sections)
                if isinstance(j_sec, dict):
                    parsed_sections = list(j_sec.items())
            except Exception:
                parsed_sections = [("Details", sections.strip())]

        if fmt == "html":
            sec_html = ""
            if content:
                sec_html += f"<section><h2>Executive Summary</h2><p>{html.escape(content)}</p></section>\n"
            for h, b in parsed_sections:
                sec_html += f"<section><h2>{html.escape(str(h))}</h2><p>{html.escape(str(b))}</p></section>\n"
            if not sec_html:
                sec_html = f"<section><h2>Overview</h2><p>Report prepared on {html.escape(str(now_date))}.</p></section>\n"
            escaped_title = html.escape(clean_title)
            body_out = (
                f"<!DOCTYPE html>\n<html>\n<head><meta charset='utf-8'><title>{escaped_title}</title></head>\n"
                f"<body>\n<h1>{escaped_title}</h1>\n<p><strong>Date:</strong> {html.escape(str(now_date))}</p>\n"
                f"{sec_html}</body>\n</html>\n"
            )
        else:
            lines = [f"# {clean_title}", f"**Date:** {now_date}", ""]
            if content:
                lines.extend(["## Executive Summary", content.strip(), ""])
            for h, b in parsed_sections:
                lines.extend([f"## {h}", str(b).strip(), ""])
            if not content and not parsed_sections:
                lines.extend(["## Overview", f"Draft report initialized on {now_date}.", ""])
            body_out = "\n".join(lines)

        out_p.write_text(body_out, encoding="utf-8")
        size_bytes = out_p.stat().st_size
        app_opened = False
        if self.os and not OsController.is_headless():
            if hasattr(self.os, "open_folder"):
                self.os.open_folder(str(out_p.parent), select_file=str(out_p))
            if hasattr(self.os, "open_file"):
                app_opened = bool(self.os.open_file(str(out_p)))

        return {
            "success": True,
            "action": "draft_report",
            "title": clean_title,
            "path": str(out_p),
            "created_file": str(out_p),
            "folder_path": str(out_p.parent),
            "app_opened": app_opened,
            "size_bytes": size_bytes,
            "format": fmt,
            "message": f"Drafted report '{clean_title}' at {out_p} ({size_bytes} bytes)."
        }

    @staticmethod
    def _normalize_headers(headers: Optional[Union[List[str], str]]) -> List[str]:
        if isinstance(headers, list):
            return [str(h).strip() for h in headers]
        if isinstance(headers, str) and headers.strip():
            try:
                parsed_h = json.loads(headers)
                if isinstance(parsed_h, list):
                    return [str(h).strip() for h in parsed_h]
            except Exception:
                return [h.strip() for h in headers.split(",") if h.strip()]
        return []

    @staticmethod
    def _parse_csv_row_line(line: str) -> List[str]:
        """Parses a plain CSV row line while rejecting broken JSON bracket/quote fragments."""
        rs = line.strip()
        if any(tok in rs for tok in ('["', '"]', "['", "']")) or rs.endswith(("]", "}")) or rs.count('"') % 2 != 0:
            raise ValueError(f"Malformed JSON/CSV row syntax: {rs!r}")
        parsed_cells = next(csv.reader([rs]), [])
        return [c.strip() for c in parsed_cells]

    @staticmethod
    def _parse_structured_rows_string(raw: str) -> Any:
        """
        Parses a bracketed JSON or Python-literal rows string with deterministic
        repair for stray single/double quotes immediately adjacent to numeric values
        (e.g. '["Chair", "Office", 250"]' or '["Chair", "Office", "250]').
        Raises ValueError('Malformed JSON rows: ...') for genuinely malformed strings.
        """
        s = raw.strip()
        try:
            return json.loads(s)
        except Exception as json_exc:
            orig_exc: Exception = json_exc

        try:
            return ast.literal_eval(s)
        except Exception:
            pass

        repaired = re.sub(
            r'([\[,]\s*)(-?\d+(?:\.\d+)?)["\'](?=\s*[,\]])',
            r"\1\2",
            s,
        )
        repaired = re.sub(
            r'([\[,]\s*)["\'](-?\d+(?:\.\d+)?)(?=\s*[,\]])',
            r"\1\2",
            repaired,
        )
        if repaired != s:
            try:
                return json.loads(repaired)
            except Exception:
                pass
            try:
                return ast.literal_eval(repaired)
            except Exception:
                pass

        raise ValueError(f"Malformed JSON rows: {orig_exc}") from orig_exc

    @staticmethod
    def _normalize_rows(
        rows: Optional[Union[List[List[Any]], List[Dict[str, Any]], str]],
        header_list: List[str],
    ) -> Tuple[List[List[Any]], List[str]]:
        row_list: List[List[Any]] = []
        headers_out = list(header_list)

        def _append_item(r: Any) -> None:
            nonlocal headers_out
            if isinstance(r, list):
                row_list.append(r)
            elif isinstance(r, dict):
                if not headers_out:
                    headers_out = list(r.keys())
                row_list.append([r.get(h, "") for h in headers_out])
            elif isinstance(r, str) and r.strip():
                rs = r.strip()
                if rs.startswith(("[", "{")):
                    sub = DocumentController._parse_structured_rows_string(rs)
                    _append_item(sub)
                else:
                    row_list.append(DocumentController._parse_csv_row_line(rs))

        def _is_single_scalar_row(seq: List[Any]) -> bool:
            return (
                bool(seq)
                and not any(isinstance(x, (list, dict)) for x in seq)
                and len(headers_out) > 1
                and not all(isinstance(x, str) and "," in x for x in seq)
            )

        if isinstance(rows, list):
            if _is_single_scalar_row(rows):
                row_list.append(rows)
            else:
                for r in rows:
                    _append_item(r)
        elif isinstance(rows, str) and rows.strip():
            s_rows = rows.strip()
            if s_rows.startswith(("[", "{")):
                parsed_r = DocumentController._parse_structured_rows_string(s_rows)
                if isinstance(parsed_r, list):
                    if _is_single_scalar_row(parsed_r):
                        row_list.append(parsed_r)
                    else:
                        for r in parsed_r:
                            _append_item(r)
                elif isinstance(parsed_r, dict):
                    _append_item(parsed_r)
                else:
                    raise ValueError("Malformed JSON rows: expected JSON array or object.")
            else:
                for line in s_rows.splitlines():
                    if line.strip():
                        row_list.append(DocumentController._parse_csv_row_line(line))
        return row_list, headers_out

    @staticmethod
    def _parse_number(val: Any) -> Optional[float]:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        s = str(val or "").strip().replace("$", "").replace(",", "")
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def create_presentation(
        self,
        path: str,
        title: str,
        slides: Optional[Union[List[Dict[str, Any]], List[str], str]] = None,
    ) -> Dict[str, Any]:
        """
        Creates a multi-slide presentation (.html or .md) with explicit slide titles and bullets.
        Never auto-pads missing slides.
        """
        clean_title = (title or "Presentation").strip()
        raw_path = (path or "presentation.html").strip()
        out_p = Path(raw_path).expanduser()
        if not out_p.is_absolute():
            self.default_docs_dir.mkdir(parents=True, exist_ok=True)
            out_p = self.default_docs_dir / out_p
        if not out_p.suffix:
            out_p = out_p.with_suffix(".html")
        out_p = out_p.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        parsed_slides: Any = slides
        if isinstance(slides, str):
            s_strip = slides.strip()
            if s_strip:
                try:
                    parsed_slides = json.loads(s_strip)
                except Exception:
                    parsed_slides = [ln.strip() for ln in s_strip.splitlines() if ln.strip()]
            else:
                parsed_slides = []

        if isinstance(parsed_slides, list) and len(parsed_slides) == 0:
            return {
                "success": False,
                "action": "create_presentation",
                "error": "Presentation slides list cannot be empty.",
            }

        normalized_slides: List[Dict[str, Any]] = []
        if parsed_slides is None:
            normalized_slides.append({"title": clean_title, "bullets": []})
        elif isinstance(parsed_slides, list):
            for idx, item in enumerate(parsed_slides, 1):
                if isinstance(item, dict):
                    s_title = str(item.get("title") or item.get("heading") or f"Slide {idx}").strip()
                    raw_bullets = item.get("bullets") or item.get("points") or item.get("content") or item.get("body") or []
                    if isinstance(raw_bullets, str):
                        bullets = [b.strip(" -*\t") for b in raw_bullets.splitlines() if b.strip()]
                    elif isinstance(raw_bullets, list):
                        bullets = [str(b).strip() for b in raw_bullets if str(b).strip()]
                    else:
                        bullets = [str(raw_bullets).strip()] if raw_bullets else []
                    normalized_slides.append({"title": s_title, "bullets": bullets})
                else:
                    normalized_slides.append({"title": str(item).strip() or f"Slide {idx}", "bullets": []})
        else:
            normalized_slides.append({"title": str(parsed_slides).strip(), "bullets": []})

        fmt = out_p.suffix.lower().lstrip(".")
        if fmt == "md":
            lines = [f"# {clean_title}", ""]
            for idx, sl in enumerate(normalized_slides, 1):
                if idx > 1:
                    lines.append("---")
                lines.append(f"## {sl['title']}")
                for b in sl["bullets"]:
                    lines.append(f"- {b}")
                lines.append("")
            out_p.write_text("\n".join(lines), encoding="utf-8")
        else:
            slide_blocks = []
            for idx, sl in enumerate(normalized_slides, 1):
                bullets_html = "".join(f"<li>{html.escape(b)}</li>" for b in sl["bullets"])
                ul_html = f"<ul>{bullets_html}</ul>" if bullets_html else ""
                slide_blocks.append(
                    f'<section class="slide" data-slide="{idx}">'
                    f"<h2>{html.escape(sl['title'])}</h2>{ul_html}</section>"
                )
            deck_html = (
                "<!DOCTYPE html>\n<html>\n<head><meta charset='utf-8'>"
                f"<title>{html.escape(clean_title)}</title></head>\n"
                f"<body>\n<h1>{html.escape(clean_title)}</h1>\n"
                + "\n".join(slide_blocks)
                + "\n</body>\n</html>\n"
            )
            out_p.write_text(deck_html, encoding="utf-8")

        size_bytes = out_p.stat().st_size
        app_opened = False
        if self.os and not OsController.is_headless():
            if hasattr(self.os, "open_folder"):
                self.os.open_folder(str(out_p.parent), select_file=str(out_p))
            if hasattr(self.os, "open_file"):
                app_opened = bool(self.os.open_file(str(out_p)))

        return {
            "success": True,
            "action": "create_presentation",
            "title": clean_title,
            "path": str(out_p),
            "created_file": str(out_p),
            "slide_count": len(normalized_slides),
            "slides": normalized_slides,
            "app_opened": app_opened,
            "size_bytes": size_bytes,
            "message": f"Created {len(normalized_slides)}-slide presentation '{clean_title}' at {out_p}.",
        }

    def create_spreadsheet(
        self,
        path: str,
        headers: Optional[Union[List[str], str]] = None,
        rows: Optional[Union[List[List[Any]], List[Dict[str, Any]], str]] = None
    ) -> Dict[str, Any]:
        """
        Creates a spreadsheet (.csv, .tsv, or .xlsx if openpyxl is available) compatible with office suites.
        """
        raw_path = (path or "spreadsheet.csv").strip()
        out_p = Path(raw_path).expanduser()
        if not out_p.is_absolute():
            self.default_docs_dir.mkdir(parents=True, exist_ok=True)
            out_p = self.default_docs_dir / out_p
        if not out_p.suffix:
            out_p = out_p.with_suffix(".csv")
        out_p = out_p.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        header_list = self._normalize_headers(headers)
        try:
            row_list, header_list = self._normalize_rows(rows, header_list)
        except ValueError as exc:
            return {
                "success": False,
                "action": "create_spreadsheet",
                "path": str(out_p),
                "error": str(exc),
            }

        if not header_list and row_list:
            header_list = [f"Column_{i+1}" for i in range(len(row_list[0]))]
        elif not header_list:
            header_list = ["Item", "Category", "Value", "Notes"]

        if out_p.suffix.lower() == ".xlsx":
            try:
                import openpyxl
            except ImportError:
                return {
                    "success": False,
                    "action": "create_spreadsheet",
                    "path": str(out_p),
                    "error": "openpyxl is required to write .xlsx spreadsheets; use .csv/.tsv or install openpyxl.",
                }
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.append(header_list)
            for r in row_list:
                ws.append(r)
            wb.save(str(out_p))
        else:
            delimiter = "\t" if out_p.suffix.lower() == ".tsv" else ","
            buf = io.StringIO()
            writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
            writer.writerow(header_list)
            for r in row_list:
                writer.writerow(r)
            out_p.write_text(buf.getvalue(), encoding="utf-8")

        size_bytes = out_p.stat().st_size
        app_opened = False
        if self.os and not OsController.is_headless():
            if hasattr(self.os, "open_folder"):
                self.os.open_folder(str(out_p.parent), select_file=str(out_p))
            if hasattr(self.os, "open_file"):
                app_opened = bool(self.os.open_file(str(out_p)))

        return {
            "success": True,
            "action": "create_spreadsheet",
            "path": str(out_p),
            "created_file": str(out_p),
            "folder_path": str(out_p.parent),
            "app_opened": app_opened,
            "headers": header_list,
            "row_count": len(row_list),
            "size_bytes": size_bytes,
            "message": f"Created spreadsheet at {out_p} with {len(header_list)} columns and {len(row_list)} row(s)."
        }

    def update_spreadsheet(
        self,
        path: str,
        append_rows: Optional[Union[List[List[Any]], List[Dict[str, Any]], str]] = None,
        update_cells: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None,
        sum_column: Optional[str] = None,
        total_label: str = "Total",
        compute_totals: bool = False,
    ) -> Dict[str, Any]:
        """
        Updates an existing spreadsheet (.csv, .tsv, or .xlsx if openpyxl available) by appending rows,
        updating cells, and computing numeric column totals/summaries.
        """
        target = Path(path).expanduser()
        if not target.is_absolute() and not target.exists():
            cand = self.default_docs_dir / target
            if cand.exists():
                target = cand
        target = target.resolve()
        if not target.is_file():
            return {"success": False, "action": "update_spreadsheet", "path": str(target), "error": f"Spreadsheet '{target}' not found."}

        is_xlsx = target.suffix.lower() == ".xlsx"
        if is_xlsx:
            try:
                import openpyxl
            except ImportError:
                return {
                    "success": False,
                    "action": "update_spreadsheet",
                    "path": str(target),
                    "error": "openpyxl is required to update .xlsx spreadsheets.",
                }
            wb = openpyxl.load_workbook(str(target))
            ws = wb.active
            all_rows = [list(row) for row in ws.iter_rows(values_only=True)]
        else:
            delimiter = "\t" if target.suffix.lower() == ".tsv" else ","
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                all_rows = list(csv.reader(f, delimiter=delimiter))

        headers: List[str] = [str(c) for c in all_rows[0]] if all_rows else []
        data_rows: List[List[Any]] = [list(r) for r in all_rows[1:]] if len(all_rows) > 1 else []

        # Strip prior total row if recomputing totals so updates stay idempotent
        if (sum_column or compute_totals) and data_rows:
            data_rows = [
                r for r in data_rows
                if not (r and str(r[0]).strip().lower() == total_label.strip().lower())
            ]

        if append_rows is not None:
            try:
                extra_rows, headers = self._normalize_rows(append_rows, headers)
            except ValueError as exc:
                return {
                    "success": False,
                    "action": "update_spreadsheet",
                    "path": str(target),
                    "error": str(exc),
                }
            data_rows.extend(extra_rows)

        if update_cells is not None:
            updates_list: List[Dict[str, Any]] = []
            if isinstance(update_cells, list):
                updates_list = [u for u in update_cells if isinstance(u, dict)]
            elif isinstance(update_cells, dict):
                if "row_index" in update_cells and "col" in update_cells:
                    updates_list = [update_cells]
                else:
                    for key, val in update_cells.items():
                        m_rc = re.match(r"^\s*(\d+)\s*[:,]\s*([^\s]+)\s*$", str(key))
                        if m_rc:
                            updates_list.append({"row_index": int(m_rc.group(1)), "col": m_rc.group(2), "value": val})
            for upd in updates_list:
                r_idx = int(upd.get("row_index", 0))
                col_ref = upd.get("col")
                c_idx = None
                if isinstance(col_ref, int) or (isinstance(col_ref, str) and col_ref.isdigit()):
                    c_idx = int(col_ref)
                elif col_ref is not None and str(col_ref) in headers:
                    c_idx = headers.index(str(col_ref))
                if 0 <= r_idx < len(data_rows) and c_idx is not None and c_idx >= 0:
                    while len(data_rows[r_idx]) <= c_idx:
                        data_rows[r_idx].append("")
                    data_rows[r_idx][c_idx] = upd.get("value", "")

        totals: Dict[str, float] = {}
        if sum_column or compute_totals:
            target_cols: List[int] = []
            if sum_column is not None:
                if str(sum_column).isdigit():
                    ci = int(sum_column)
                    if 0 <= ci < len(headers):
                        target_cols.append(ci)
                else:
                    for idx, h in enumerate(headers):
                        if h.strip().lower() == str(sum_column).strip().lower():
                            target_cols.append(idx)
                            break
                if not target_cols:
                    return {
                        "success": False,
                        "action": "update_spreadsheet",
                        "path": str(target),
                        "error": f"Column '{sum_column}' not found in headers {headers}.",
                    }
            else:
                for ci in range(len(headers)):
                    nums = [self._parse_number(r[ci]) for r in data_rows if ci < len(r)]
                    if nums and any(n is not None for n in nums) and all(
                        (n is not None or str(r[ci] if ci < len(r) else "").strip() == "")
                        for n, r in zip(nums, data_rows)
                    ):
                        target_cols.append(ci)

            if target_cols and headers:
                total_row: List[Any] = [""] * len(headers)
                total_row[0] = total_label
                last_data_excel_row = len(data_rows) + 1
                for ci in target_cols:
                    col_sum = sum(
                        n for n in (self._parse_number(r[ci]) for r in data_rows if ci < len(r))
                        if n is not None
                    )
                    rounded = round(col_sum, 4)
                    if rounded.is_integer():
                        rounded = int(rounded)
                    totals[headers[ci]] = rounded
                    if is_xlsx:
                        from openpyxl.utils import get_column_letter
                        col_letter = get_column_letter(ci + 1)
                        total_row[ci] = f"=SUM({col_letter}2:{col_letter}{last_data_excel_row})" if data_rows else 0
                    else:
                        total_row[ci] = rounded
                data_rows.append(total_row)

        if is_xlsx:
            wb_out = openpyxl.Workbook()
            ws_out = wb_out.active
            if headers:
                ws_out.append(headers)
            for r in data_rows:
                ws_out.append(r)
            wb_out.save(str(target))
        else:
            delimiter = "\t" if target.suffix.lower() == ".tsv" else ","
            buf = io.StringIO()
            writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
            if headers:
                writer.writerow(headers)
            for r in data_rows:
                writer.writerow(r)
            target.write_text(buf.getvalue(), encoding="utf-8")

        return {
            "success": True,
            "action": "update_spreadsheet",
            "path": str(target),
            "created_file": str(target),
            "headers": headers,
            "row_count": len(data_rows),
            "totals": totals,
            "size_bytes": target.stat().st_size,
            "message": f"Updated spreadsheet {target} ({len(data_rows)} rows, totals={totals}).",
        }

    def read_spreadsheet(self, path: str, max_rows: int = 50) -> Dict[str, Any]:
        """Reads a CSV or TSV spreadsheet and returns structured headers and rows."""
        target = Path(path).expanduser()
        if not target.is_absolute() and not target.exists():
            cand = self.default_docs_dir / target
            if cand.exists():
                target = cand
        target = target.resolve()
        if not target.is_file():
            return {"success": False, "action": "read_spreadsheet", "path": str(target), "error": f"Spreadsheet '{target}' not found."}

        delimiter = "\t" if target.suffix.lower() == ".tsv" else ","
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            reader = list(csv.reader(f, delimiter=delimiter))

        headers = reader[0] if reader else []
        data_rows = reader[1:max_rows + 1] if len(reader) > 1 else []

        return {
            "success": True,
            "action": "read_spreadsheet",
            "path": str(target),
            "headers": headers,
            "total_rows": max(0, len(reader) - 1),
            "rows": data_rows,
            "summary": f"Spreadsheet '{target.name}': {len(headers)} columns ({', '.join(headers)}), {max(0, len(reader) - 1)} row(s)."
        }

    def review_document(self, path: str, open_in_office: bool = True) -> Dict[str, Any]:
        """
        Reviews a shared or local document (.md, .txt, .csv, .html, .docx, .odt),
        extracting text preview, headings, and word count, and optionally opening in an office suite.
        """
        target = Path(path).expanduser()
        if not target.is_absolute() and not target.exists():
            for root_cand in (self.default_docs_dir, Path.home() / "Desktop", Path.home() / "Downloads"):
                if (root_cand / target).exists():
                    target = root_cand / target
                    break
        target = target.resolve()

        if not target.is_file():
            return {"success": False, "action": "review_document", "path": str(target), "error": f"Document '{target}' not found."}

        ext = target.suffix.lower()
        extracted_text = ""

        try:
            if ext == ".docx" and zipfile.is_zipfile(target):
                with zipfile.ZipFile(target, "r") as zf:
                    if "word/document.xml" in zf.namelist():
                        xml_content = zf.read("word/document.xml").decode("utf-8", errors="ignore")
                        extracted_text = re.sub(r"<[^>]+>", " ", xml_content)
            elif ext == ".odt" and zipfile.is_zipfile(target):
                with zipfile.ZipFile(target, "r") as zf:
                    if "content.xml" in zf.namelist():
                        xml_content = zf.read("content.xml").decode("utf-8", errors="ignore")
                        extracted_text = re.sub(r"<[^>]+>", " ", xml_content)
            else:
                extracted_text = target.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return {"success": False, "action": "review_document", "path": str(target), "error": str(e)}

        words = extracted_text.split()
        lines = [line.strip() for line in extracted_text.splitlines() if line.strip()]
        headings = [line for line in lines if line.startswith("#") or line.isupper()][:10]
        preview = "\n".join(lines[:25])[:1200]

        opened = False
        if open_in_office and self.os and not OsController.is_headless():
            if hasattr(self.os, "open_file"):
                opened = bool(self.os.open_file(str(target)))
            else:
                opened = bool(self.os.open_app(str(target)))

        return {
            "success": True,
            "action": "review_document",
            "path": str(target),
            "filename": target.name,
            "extension": ext,
            "word_count": len(words),
            "line_count": len(lines),
            "headings": headings,
            "preview": preview,
            "opened_in_office": opened,
            "summary": f"Reviewed '{target.name}' ({len(words)} words, {len(lines)} lines).\nPreview:\n{preview[:400]}"
        }

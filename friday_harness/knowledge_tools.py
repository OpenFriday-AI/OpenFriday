"""
Friday Harness — Knowledge-Delegation Tools (Search, Fetch, Memory, Local Docs)
================================================================================
Fast, structured retrieval tools designed so our 2B `LFM3-Omni-2B` model
delegates factual/dynamic knowledge instead of hallucinating from weights.

Every tool returns a uniform structured citation contract:
    {
        "success": bool,
        "action": str,
        "query": str,
        "offline": bool,
        "untrusted": True,  # External/retrieved content is ALWAYS untrusted data
        "citations": [{"title": ..., "source": ..., "snippet": ..., "source_type": ...}],
        "summary": str,
    }
"""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .browser import BrowserController
from .runtime.memory import MemoryCore
from .safety import RiskTier, redact_secrets
from .tool_registry import ToolRegistry, ToolSpec

_TEXT_DOC_EXTS = frozenset(
    {".md", ".txt", ".rst", ".py", ".json", ".yaml", ".yml", ".toml", ".csv", ".log", ".html"}
)


def _record_knowledge_telemetry(
    telemetry_collector: Optional[Any],
    tool_name: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """Non-blocking O(1) Schema v2 hook for knowledge-delegation calls."""
    if telemetry_collector is not None:
        try:
            telemetry_collector.record_knowledge_call(
                tool_name,
                offline=bool(result.get("offline", False)),
                success=bool(result.get("success", False)),
                abstained=bool(result.get("offline", False)),
            )
        except Exception:
            pass
    return result


def web_search(
    query: str,
    *,
    max_results: int = 5,
    browser: Optional[BrowserController] = None,
    telemetry_collector: Optional[Any] = None,
) -> Dict[str, Any]:
    """Structured web search with citation contract and honest offline reporting."""
    clean_q = " ".join(str(query or "").split()).strip()
    if not clean_q:
        return {
            "success": False,
            "action": "web_search",
            "query": "",
            "offline": False,
            "untrusted": True,
            "citations": [],
            "error": "Query cannot be empty.",
        }

    ctrl = browser or BrowserController()
    raw = ctrl.search(query=clean_q, max_results=max(1, min(10, int(max_results))), open_in_browser=False)
    results = raw.get("results") or []
    citations = [
        {
            "title": str(r.get("title") or ""),
            "source": str(r.get("url") or ""),
            "snippet": str(redact_secrets(r.get("snippet") or r.get("description") or "")),
            "source_type": "web",
        }
        for r in results
    ]

    if not citations:
        raw_error_kind = str(raw.get("error_kind") or "").strip()
        if raw_error_kind == "no_results":
            return _record_knowledge_telemetry(
                telemetry_collector,
                "web_search",
                {
                    "success": True,
                    "action": "web_search",
                    "query": clean_q,
                    "offline": False,
                    "error_kind": "no_results",
                    "untrusted": True,
                    "count": 0,
                    "citations": [],
                    "summary": f"Search completed with 0 matching results for '{clean_q}'.",
                },
            )
        if raw_error_kind and raw_error_kind != "network_error":
            err_msg = str(
                raw.get("error")
                or f"Live web search failed ({raw_error_kind})."
            )
            return _record_knowledge_telemetry(
                telemetry_collector,
                "web_search",
                {
                    "success": False,
                    "action": "web_search",
                    "query": clean_q,
                    "offline": False,
                    "error_kind": raw_error_kind,
                    "untrusted": True,
                    "citations": [],
                    "error": err_msg,
                    "summary": f"Web search error ({raw_error_kind}); abstain from guessing unverified facts.",
                },
            )
        return _record_knowledge_telemetry(
            telemetry_collector,
            "web_search",
            {
                "success": False,
                "action": "web_search",
                "query": clean_q,
                "offline": True,
                **({"error_kind": raw_error_kind} if raw_error_kind else {}),
                "untrusted": True,
                "citations": [],
                "error": str(
                    raw.get("error")
                    or "No live web search results available (offline or search endpoint unreachable)."
                ),
                "summary": "Live web search unavailable; abstain from guessing unverified facts.",
            },
        )

    summary = "\n".join(
        f"[{i + 1}] {c['title']} ({c['source']}): {c['snippet']}" for i, c in enumerate(citations)
    )
    return _record_knowledge_telemetry(
        telemetry_collector,
        "web_search",
        {
            "success": True,
            "action": "web_search",
            "query": clean_q,
            "offline": False,
            "untrusted": True,
            "count": len(citations),
            "citations": citations,
            "summary": summary,
        },
    )


def fetch_page(
    url: str,
    *,
    max_chars: int = 4000,
    timeout_sec: float = 8.0,
) -> Dict[str, Any]:
    """Fetch and clean text from an HTTP(S) webpage as untrusted cited data."""
    clean_url = str(url or "").strip()
    if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
        return {
            "success": False,
            "action": "fetch_page",
            "url": clean_url,
            "offline": False,
            "untrusted": True,
            "citations": [],
            "error": "Only http:// and https:// URLs are allowed.",
        }

    try:
        req = urllib.request.Request(
            clean_url,
            headers={"User-Agent": "OpenFriday/0.3 (+https://github.com/openfriday)"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_html = resp.read(256_000).decode("utf-8", errors="ignore")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "success": False,
            "action": "fetch_page",
            "url": clean_url,
            "offline": True,
            "untrusted": True,
            "citations": [],
            "error": f"Failed to fetch page (offline or unreachable): {exc}",
        }

    title_m = re.search(r"<title[^>]*>([\s\S]*?)</title>", raw_html, re.IGNORECASE)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1)).strip()) if title_m else clean_url
    cleaned = re.sub(r"(?is)<(?:script|style|noscript)[^>]*>[\s\S]*?</(?:script|style|noscript)>", " ", raw_html)
    cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
    cleaned = " ".join(cleaned.split())
    cleaned = str(redact_secrets(cleaned[: max(200, int(max_chars))]))

    citation = {
        "title": title,
        "source": clean_url,
        "snippet": cleaned[:320],
        "source_type": "web_page",
    }
    return {
        "success": True,
        "action": "fetch_page",
        "url": clean_url,
        "title": title,
        "content": cleaned,
        "offline": False,
        "untrusted": True,
        "citations": [citation],
        "summary": f"{title} ({clean_url}): {cleaned[:320]}",
    }


def memory_search(
    query: str,
    *,
    memory_core: MemoryCore,
    tiers: Optional[List[str]] = None,
    limit: int = 5,
) -> Dict[str, Any]:
    """Search durable SQLite FTS5 memory and return structured citations."""
    clean_q = " ".join(str(query or "").split()).strip()
    if not clean_q:
        return {
            "success": False,
            "action": "memory_search",
            "query": "",
            "offline": False,
            "untrusted": True,
            "citations": [],
            "error": "Query cannot be empty.",
        }

    records = memory_core.search(clean_q, tiers=tiers, limit=max(1, min(20, int(limit))))
    citations = [
        {
            "title": f"{r.tier}:{r.kind}",
            "source": f"memory://{r.id}",
            "snippet": r.content,
            "source_type": f"memory:{r.provenance}",
            "status": r.status,
        }
        for r in records
    ]
    return {
        "success": True,
        "action": "memory_search",
        "query": clean_q,
        "offline": False,
        "untrusted": True,
        "count": len(citations),
        "citations": citations,
        "context_block": MemoryCore.format_as_untrusted_context(records),
    }


def local_doc_search(
    query: str,
    *,
    roots: Iterable[Path],
    max_results: int = 5,
    max_file_bytes: int = 512_000,
) -> Dict[str, Any]:
    """Fast lexical search over authorized local document roots with file/line citations."""
    clean_q = " ".join(str(query or "").split()).strip()
    if not clean_q:
        return {
            "success": False,
            "action": "local_doc_search",
            "query": "",
            "offline": False,
            "untrusted": True,
            "citations": [],
            "error": "Query cannot be empty.",
        }

    terms = [t.lower() for t in re.findall(r"[a-zA-Z0-9_]+", clean_q) if len(t) >= 2]
    if not terms:
        terms = [clean_q.lower()]

    scored: List[tuple[int, Dict[str, Any]]] = []
    for root in roots:
        root_path = Path(root).expanduser().resolve()
        if not root_path.exists():
            continue
        files = [root_path] if root_path.is_file() else list(root_path.rglob("*"))
        for fp in files:
            if not fp.is_file() or fp.suffix.lower() not in _TEXT_DOC_EXTS:
                continue
            try:
                if fp.stat().st_size > max_file_bytes:
                    continue
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            low = text.lower()
            score = sum(low.count(term) for term in terms)
            if score <= 0:
                continue

            # Extract best matching line snippet
            best_line = ""
            best_line_no = 1
            for idx, line in enumerate(text.splitlines(), start=1):
                l_low = line.lower()
                if any(term in l_low for term in terms):
                    best_line = line.strip()[:240]
                    best_line_no = idx
                    break

            scored.append(
                (
                    score,
                    {
                        "title": fp.name,
                        "source": f"{fp}#L{best_line_no}",
                        "snippet": str(redact_secrets(best_line)),
                        "source_type": "local_doc",
                        "score": score,
                    },
                )
            )

    scored.sort(key=lambda item: item[0], reverse=True)
    citations = [item[1] for item in scored[: max(1, min(20, int(max_results)))]]
    return {
        "success": True,
        "action": "local_doc_search",
        "query": clean_q,
        "offline": False,
        "untrusted": True,
        "count": len(citations),
        "citations": citations,
        "summary": "\n".join(
            f"[{i + 1}] {c['title']} ({c['source']}): {c['snippet']}" for i, c in enumerate(citations)
        ),
    }


def register_knowledge_tools(
    registry: ToolRegistry,
    *,
    memory_core: Optional[MemoryCore] = None,
    doc_roots: Optional[Iterable[Path]] = None,
    browser: Optional[BrowserController] = None,
    telemetry_collector: Optional[Any] = None,
) -> List[str]:
    """Register structured read-only knowledge-delegation tools into a `ToolRegistry`."""
    roots = list(doc_roots or ())
    registered: List[str] = []

    specs = [
        ToolSpec(
            name="web_search",
            description="Search the live web for factual or current information and return structured citations.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Maximum results (1-10)"},
                },
                "required": ["query"],
            },
            category="knowledge",
            risk_tier=RiskTier.READ_ONLY,
            source="knowledge",
            handler=lambda query, max_results=5: web_search(
                query,
                max_results=max_results,
                browser=browser,
                telemetry_collector=telemetry_collector,
            ),
        ),
        ToolSpec(
            name="fetch_page",
            description="Fetch and extract clean text from a web URL with citation metadata.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "HTTP(S) URL to fetch"},
                    "max_chars": {"type": "integer", "description": "Max characters to return"},
                },
                "required": ["url"],
            },
            category="knowledge",
            risk_tier=RiskTier.READ_ONLY,
            source="knowledge",
            handler=lambda url, max_chars=4000: _record_knowledge_telemetry(
                telemetry_collector, "fetch_page", fetch_page(url, max_chars=max_chars)
            ),
        ),
        ToolSpec(
            name="local_doc_search",
            description="Search authorized local documentation and notes for relevant snippets and line citations.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords"},
                    "max_results": {"type": "integer", "description": "Maximum matching documents"},
                },
                "required": ["query"],
            },
            category="knowledge",
            risk_tier=RiskTier.READ_ONLY,
            source="knowledge",
            handler=lambda query, max_results=5: _record_knowledge_telemetry(
                telemetry_collector,
                "local_doc_search",
                local_doc_search(query, roots=roots, max_results=max_results),
            ),
        ),
    ]

    if memory_core is not None:
        specs.append(
            ToolSpec(
                name="memory_search",
                description="Search Friday's local SQLite FTS5 memory for prior user facts, outcomes, and procedures.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "limit": {"type": "integer", "description": "Maximum records"},
                    },
                    "required": ["query"],
                },
                category="knowledge",
                risk_tier=RiskTier.READ_ONLY,
                source="knowledge",
                handler=lambda query, limit=5: _record_knowledge_telemetry(
                    telemetry_collector,
                    "memory_search",
                    memory_search(query, memory_core=memory_core, limit=limit),
                ),
            )
        )

    for spec in specs:
        registry.register(spec, replace=True)
        registered.append(spec.name)
    return registered

"""
Friday Harness - Browser & Web Automation Module
================================================
Cross-platform web searching, URL navigation, content extraction,
tutorials lookup, news reading, quick answers, and documentation checking.
Adapted from Open Interpreter's computer.browser architecture and optimized
for low-latency local multimodal agents.
"""

import ast
import operator
import re
import json
import html
import logging
import urllib.error
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Optional, Dict, Any, List

from .os_control import OsController

logger = logging.getLogger("FridayBrowserController")


OFFICIAL_DOC_URLS: Dict[str, str] = {
    "python": "https://docs.python.org/3/search.html?q={q}",
    "javascript": "https://developer.mozilla.org/en-US/search?q={q}",
    "js": "https://developer.mozilla.org/en-US/search?q={q}",
    "mdn": "https://developer.mozilla.org/en-US/search?q={q}",
    "typescript": "https://www.typescriptlang.org/docs/",
    "react": "https://react.dev/reference/react",
    "rust": "https://doc.rust-lang.org/std/?search={q}",
    "go": "https://pkg.go.dev/search?q={q}",
    "golang": "https://pkg.go.dev/search?q={q}",
    "linux": "https://wiki.archlinux.org/index.php?search={q}",
    "arch": "https://wiki.archlinux.org/index.php?search={q}",
    "git": "https://git-scm.com/docs/{q}",
    "docker": "https://docs.docker.com/search/?q={q}",
    "pytorch": "https://pytorch.org/docs/stable/search.html?q={q}",
    "numpy": "https://numpy.org/doc/stable/reference/index.html",
    "qt": "https://doc.qt.io/qt-6/search-results.html?q={q}",
    "bash": "https://www.gnu.org/software/bash/manual/bash.html",
}


class BrowserController:
    """
    Controls web searching, navigation, tutorials, news, quick answers,
    documentation lookups, and page content extraction.
    """

    def __init__(self, os_controller: Optional[OsController] = None):
        self.os = os_controller or OsController()

    def search(
        self,
        query: str,
        max_results: int = 5,
        open_in_browser: bool = False
    ) -> Dict[str, Any]:
        """
        Executes a real-time web search for the given query without external API keys.
        Returns a list of matching results (title, url, description snippet).
        Optionally launches the search query in the user's desktop browser.
        """
        clean_q = query.strip()
        if not clean_q:
            return {"success": False, "error": "Query cannot be empty."}

        results: List[Dict[str, str]] = []
        error_kind = ""
        error_detail = ""
        http_status: Optional[int] = None

        # 1. Query DuckDuckGo Lite endpoint
        try:
            encoded_data = urllib.parse.urlencode({"q": clean_q}).encode("utf-8")
            req = urllib.request.Request(
                "https://lite.duckduckgo.com/lite/",
                data=encoded_data,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/119.0"}
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                http_status = int(getattr(resp, "status", 200) or 200)
                raw_html = resp.read().decode("utf-8", errors="ignore")

            links = re.findall(
                r"<a rel=[\"']nofollow[\"'] href=[\"']([^\"']+)[\"'][^>]*class=[\"']result-link[\"']>([\s\S]*?)</a>",
                raw_html
            )
            snippets = re.findall(
                r"<td class=[\"']result-snippet[\"']>([\s\S]*?)</td>",
                raw_html
            )

            for (link_url, link_title), snip in zip(links[:max_results], snippets[:max_results]):
                clean_title = html.unescape(re.sub(r"<[^>]+>", "", link_title).strip())
                clean_desc = html.unescape(re.sub(r"<[^>]+>", "", snip).strip())
                results.append({
                    "title": clean_title,
                    "url": link_url,
                    "description": clean_desc,
                    "snippet": clean_desc
                })

            if not results:
                low_html = raw_html.lower()
                if any(tok in low_html for tok in ("anomaly", "captcha", "challenge-form", "bot check", "unusual traffic")):
                    error_kind = "blocked"
                    error_detail = "Search endpoint returned an anti-bot or CAPTCHA challenge."
                elif "no results" in low_html or "did not match" in low_html:
                    error_kind = "no_results"
                elif raw_html.strip():
                    error_kind = "parse_mismatch"
                    error_detail = "Search endpoint returned HTML without recognizable result entries."
                else:
                    error_kind = "no_results"
        except urllib.error.HTTPError as e:
            http_status = int(e.code)
            if e.code == 429:
                error_kind = "rate_limited"
                error_detail = f"Search endpoint rate-limited the request (HTTP {e.code})."
            elif e.code in (403, 418, 503):
                error_kind = "blocked"
                error_detail = f"Search endpoint rejected the request (HTTP {e.code})."
            else:
                error_kind = "http_error"
                error_detail = f"Search endpoint returned HTTP {e.code}."
            logger.warning("Web search HTTP error (%s): %s", error_kind, error_detail)
        except Exception as e:
            error_kind = "network_error"
            error_detail = str(e) or "Search endpoint unreachable."
            logger.warning("Web search network error: %s", error_detail)

        # 2. If open_in_browser requested or 0 results found, launch search in desktop browser
        if (open_in_browser or not results) and self.os and not OsController.is_headless():
            search_url = f"https://www.google.com/search?q={urllib.parse.quote_plus(clean_q)}"
            self.os.open_app(search_url)

        failed = bool(error_kind and error_kind != "no_results")
        is_offline = error_kind == "network_error"
        formatted_summary = "\n".join([
            f"[{i+1}] {r['title']}\n    URL: {r['url']}\n    Snippet: {r['description']}"
            for i, r in enumerate(results)
        ]) if results else (
            error_detail or f"No matching web results found for: '{clean_q}'"
        )

        payload: Dict[str, Any] = {
            "success": not failed,
            "offline": is_offline,
            "action": "search",
            "query": clean_q,
            "count": len(results),
            "results": results,
            "summary": formatted_summary,
        }
        if error_kind:
            payload["error_kind"] = error_kind
        if error_detail:
            payload["error"] = error_detail
        if http_status is not None:
            payload["http_status"] = http_status
        return payload

    def lookup_tutorial(
        self,
        topic: str,
        open_in_browser: bool = True
    ) -> Dict[str, Any]:
        """
        Looks up step-by-step tutorials and learning guides for the given topic.
        """
        clean_topic = topic.strip()
        if not clean_topic:
            return {"success": False, "error": "Tutorial topic cannot be empty."}

        tutorial_query = clean_topic if "tutorial" in clean_topic.lower() else f"{clean_topic} tutorial step by step guide"
        search_res = self.search(query=tutorial_query, max_results=5, open_in_browser=False)
        results = search_res.get("results", [])

        if not results:
            opened = False
            if open_in_browser and self.os and not OsController.is_headless():
                target_url = f"https://www.google.com/search?q={urllib.parse.quote_plus(tutorial_query)}"
                opened = bool(self.os.open_app(target_url))
            return {
                "success": False,
                "offline": True,
                "action": "lookup_tutorial",
                "topic": clean_topic,
                "query": tutorial_query,
                "count": 0,
                "results": [],
                "top_tutorial": None,
                "browser_opened": opened,
                "error": f"No live tutorial results found for '{clean_topic}' (offline or search endpoint unreachable).",
                "summary": f"Live tutorial search unavailable for '{clean_topic}'; no results fabricated.",
            }

        opened = False
        if open_in_browser and self.os and not OsController.is_headless():
            target_url = results[0].get("url") or f"https://www.google.com/search?q={urllib.parse.quote_plus(tutorial_query)}"
            opened = bool(self.os.open_app(target_url))

        return {
            "success": True,
            "offline": False,
            "action": "lookup_tutorial",
            "topic": clean_topic,
            "query": tutorial_query,
            "count": len(results),
            "results": results,
            "top_tutorial": results[0] if results else None,
            "browser_opened": opened,
            "summary": f"Found {len(results)} tutorial(s) for '{clean_topic}':\n" + "\n".join(
                f"- {r['title']} ({r['url']})" for r in results[:3]
            )
        }

    def read_news(
        self,
        topic: str = "technology",
        max_items: int = 5,
        open_in_browser: bool = True
    ) -> Dict[str, Any]:
        """
        Reads current news headlines for a topic via RSS feeds or web news search.
        Returns `offline=True` when no live headlines can be retrieved instead of fabricating data.
        """
        clean_topic = (topic or "technology").strip()
        headlines: List[Dict[str, str]] = []

        # 1. Try Google News RSS feed for the topic
        try:
            encoded_t = urllib.parse.quote_plus(clean_topic)
            rss_url = f"https://news.google.com/rss/search?q={encoded_t}&hl=en-US&gl=US&ceid=US:en"
            req = urllib.request.Request(
                rss_url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item")[:max_items]:
                title_el = item.find("title")
                link_el = item.find("link")
                source_el = item.find("source")
                title_txt = title_el.text.strip() if (title_el is not None and title_el.text) else "News Item"
                link_txt = link_el.text.strip() if (link_el is not None and link_el.text) else "https://news.google.com"
                src_txt = source_el.text.strip() if (source_el is not None and source_el.text) else "News Feed"
                headlines.append({
                    "title": title_txt,
                    "source": src_txt,
                    "url": link_txt,
                    "snippet": f"{title_txt} ({src_txt})"
                })
        except Exception as e:
            logger.debug(f"RSS news fetch note: {e}")

        # 2. Fallback to DuckDuckGo Lite search if RSS unavailable
        if not headlines:
            s_res = self.search(f"{clean_topic} latest news headlines", max_results=max_items, open_in_browser=False)
            for r in s_res.get("results", [])[:max_items]:
                headlines.append({
                    "title": r.get("title", ""),
                    "source": "Web News",
                    "url": r.get("url", ""),
                    "snippet": r.get("description", "")
                })

        # 3. Honest offline reporting — never fabricate fake news headlines.
        if not headlines:
            opened = False
            if open_in_browser and self.os and not OsController.is_headless():
                opened = bool(self.os.open_app("https://news.google.com"))
            return {
                "success": False,
                "offline": True,
                "action": "read_news",
                "topic": clean_topic,
                "count": 0,
                "headlines": [],
                "results": [],
                "browser_opened": opened,
                "error": f"No live news headlines available for '{clean_topic}' (offline or feed unreachable).",
                "summary": f"Live news unavailable for '{clean_topic}'; no headlines fabricated.",
            }

        opened = False
        if open_in_browser and self.os and not OsController.is_headless():
            opened = bool(self.os.open_app(headlines[0]["url"] if headlines else "https://news.google.com"))

        summary_lines = [f"[{i+1}] {h['title']} ({h.get('source', 'News')})" for i, h in enumerate(headlines)]
        return {
            "success": True,
            "offline": False,
            "action": "read_news",
            "topic": clean_topic,
            "count": len(headlines),
            "headlines": headlines,
            "results": headlines,
            "browser_opened": opened,
            "summary": f"Top '{clean_topic}' news headlines:\n" + "\n".join(summary_lines)
        }

    def quick_answer(self, question: str, open_in_browser: bool = True) -> Dict[str, Any]:
        """
        Searches for a concise answer to a quick factual question, definition, or calculation.
        """
        clean_q = question.strip()
        if not clean_q:
            return {"success": False, "error": "Question cannot be empty."}

        answer_text = ""
        source_url = ""

        # 1. Safe AST arithmetic/math evaluation (explicitly disallows Pow /**/ to prevent CPU/RAM DoS)
        math_candidate = re.sub(r"^(?:what\s+is|calculate|compute|solve)\s+", "", clean_q, flags=re.IGNORECASE).strip(" ?=")
        if re.match(r"^[\d\s\+\-\*\/\(\)\.\%]+$", math_candidate):
            try:
                _bin_ops = {
                    ast.Add: operator.add,
                    ast.Sub: operator.sub,
                    ast.Mult: operator.mul,
                    ast.Div: operator.truediv,
                    ast.FloorDiv: operator.floordiv,
                    ast.Mod: operator.mod,
                }
                _un_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}

                def _eval_node(node: ast.AST) -> float:
                    if isinstance(node, ast.Expression):
                        return _eval_node(node.body)
                    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                        return node.value
                    if isinstance(node, ast.BinOp) and type(node.op) in _bin_ops:
                        return _bin_ops[type(node.op)](_eval_node(node.left), _eval_node(node.right))
                    if isinstance(node, ast.UnaryOp) and type(node.op) in _un_ops:
                        return _un_ops[type(node.op)](_eval_node(node.operand))
                    raise ValueError("Unsupported math expression")

                val = _eval_node(ast.parse(math_candidate, mode="eval"))
                answer_text = f"{math_candidate} = {val}"
                opened = False
                if open_in_browser and self.os and not OsController.is_headless():
                    opened = bool(self.os.open_app(f"https://www.google.com/search?q={urllib.parse.quote_plus(clean_q)}"))
                return {
                    "success": True,
                    "action": "quick_answer",
                    "question": clean_q,
                    "answer": answer_text,
                    "source": "local_calculator",
                    "browser_opened": opened,
                    "summary": answer_text
                }
            except Exception:
                pass

        # 2. Query DuckDuckGo Instant Answer JSON API
        try:
            api_url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(clean_q)}&format=json&no_html=1&skip_disambig=1"
            req = urllib.request.Request(api_url, headers={"User-Agent": "FridayAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=4.5) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            abstract = (data.get("AbstractText") or data.get("Answer") or data.get("Definition") or "").strip()
            if abstract:
                answer_text = abstract
                source_url = data.get("AbstractURL") or ""
        except Exception:
            pass

        # 3. Fallback to top search snippet
        if not answer_text:
            s_res = self.search(clean_q, max_results=3, open_in_browser=False)
            results = s_res.get("results", [])
            if results:
                answer_text = results[0].get("description") or results[0].get("title", "")
                source_url = results[0].get("url", "")
            else:
                answer_text = f"Searched for '{clean_q}'."

        opened = False
        if open_in_browser and self.os and not OsController.is_headless():
            target_u = source_url or f"https://www.google.com/search?q={urllib.parse.quote_plus(clean_q)}"
            opened = bool(self.os.open_app(target_u))

        return {
            "success": True,
            "action": "quick_answer",
            "question": clean_q,
            "answer": answer_text,
            "url": source_url,
            "browser_opened": opened,
            "summary": f"Answer: {answer_text}" + (f" (Source: {source_url})" if source_url else "")
        }

    def check_documentation(
        self,
        topic: str,
        query: str = "",
        open_in_browser: bool = True
    ) -> Dict[str, Any]:
        """
        Looks up technical documentation for a programming language, library, or OS tool.
        """
        clean_topic = topic.strip().lower()
        clean_query = query.strip()

        if not clean_topic and not clean_query:
            return {"success": False, "error": "Documentation topic or query is required."}

        # Split topic if user passed "python asyncio" in topic and empty query
        if not clean_query and " " in clean_topic:
            parts = clean_topic.split(" ", 1)
            if parts[0] in OFFICIAL_DOC_URLS:
                clean_topic, clean_query = parts[0], parts[1]

        doc_template = OFFICIAL_DOC_URLS.get(clean_topic)
        encoded_q = urllib.parse.quote_plus(clean_query or clean_topic)
        if doc_template:
            doc_url = doc_template.format(q=encoded_q)
        else:
            doc_url = f"https://devdocs.io/#q={urllib.parse.quote_plus((clean_topic + ' ' + clean_query).strip())}"

        search_q = f"{clean_topic} {clean_query} official documentation".strip()
        s_res = self.search(search_q, max_results=4, open_in_browser=False)
        results = s_res.get("results", [])

        opened = False
        if open_in_browser and self.os and not OsController.is_headless():
            opened = bool(self.os.open_app(doc_url))

        snippet = results[0].get("description", "") if results else f"Official documentation resource for {clean_topic} {clean_query}".strip()

        doc_label = f"{clean_topic} {clean_query}".strip()
        return {
            "success": True,
            "action": "check_documentation",
            "topic": clean_topic,
            "query": clean_query,
            "doc_url": doc_url,
            "results": results,
            "snippet": snippet,
            "browser_opened": opened,
            "summary": f"Documentation for '{doc_label}': {doc_url}\n{snippet}"
        }

    def open(self, url: str) -> Dict[str, Any]:
        """
        Navigates to a specific website URL in the user's default browser.
        """
        clean_url = url.strip()
        if not clean_url:
            return {"success": False, "error": "URL cannot be empty."}

        if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
            clean_url = f"https://{clean_url}"

        ok = self.os.open_app(clean_url)
        return {
            "success": bool(ok),
            "action": "open_url",
            "url": clean_url
        }

    def get_content(self, url: str, max_chars: int = 2500) -> Dict[str, Any]:
        """
        Fetches web page HTML and returns readable text content.
        """
        clean_url = url.strip()
        if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
            clean_url = f"https://{clean_url}"

        try:
            req = urllib.request.Request(
                clean_url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                raw_html = resp.read().decode("utf-8", errors="ignore")

            # Remove scripts, styles, head
            raw_html = re.sub(r"<(script|style|head|noscript)[\s\S]*?</\1>", "", raw_html, flags=re.IGNORECASE)
            # Replace paragraph / line breaks
            text = re.sub(r"<(?:p|div|br|h[1-6]|li)[\s\S]*?>", "\n", raw_html, flags=re.IGNORECASE)
            # Remove all tags
            text = re.sub(r"<[^>]+>", "", text)
            # Unescape entities
            text = html.unescape(text)
            # Normalize whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            clean_text = "\n".join(lines)[:max_chars]

            return {
                "success": True,
                "action": "get_content",
                "url": clean_url,
                "content": clean_text
            }
        except Exception as e:
            return {"success": False, "url": clean_url, "error": str(e)}

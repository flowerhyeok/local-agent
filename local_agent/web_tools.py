"""Stdlib-only web search and URL text fetcher for online lookups."""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import ClassVar

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
MAX_WEB_CHARS = 6000
MAX_WEB_CHARS_HARD = 12000


class _ReadableTextParser(HTMLParser):
    """Extract title and visible text while skipping script/style/noscript blocks."""

    _SKIP_TAGS: ClassVar[set[str]] = {"script", "style", "noscript", "svg"}
    _BLOCK_TAGS: ClassVar[set[str]] = {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
    }

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)


def extract_readable_text(raw_html: str) -> tuple[str, str]:
    """Return (title, cleaned_text) from raw HTML."""
    parser = _ReadableTextParser()
    parser.feed(raw_html)
    parser.close()
    title = " ".join("".join(parser.title_parts).split())
    lines = [" ".join(line.split()) for line in "".join(parser.text_parts).splitlines()]
    body = "\n".join(line for line in lines if line)
    return title, body


def _unwrap_ddg_url(href: str) -> str:
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("uddg"):
            return qs["uddg"][0]
    return href


def parse_ddg_html_results(raw_html: str, max_results: int = 5) -> list[dict[str, str]]:
    """Parse DuckDuckGo HTML search results using regex over result blocks."""
    results: list[dict[str, str]] = []
    link_re = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.DOTALL | re.IGNORECASE,
    )
    snippet_re = re.compile(
        r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
        re.DOTALL | re.IGNORECASE,
    )
    blocks = re.split(r'<div[^>]*class="[^"]*result\b[^"]*"', raw_html)
    for block in blocks[1:]:
        m_link = link_re.search(block)
        if not m_link:
            continue
        url = _unwrap_ddg_url(html.unescape(m_link.group(1)))
        title = " ".join(
            html.unescape(re.sub(r"<[^>]+>", " ", m_link.group(2))).split()
        )
        m_snip = snippet_re.search(block)
        snippet = ""
        if m_snip:
            snippet = " ".join(
                html.unescape(re.sub(r"<[^>]+>", " ", m_snip.group(1))).split()
            )
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def fetch_url_text(url: str, max_chars: int = MAX_WEB_CHARS) -> str:
    """Fetch a webpage (http/https) and extract readable text."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "Error: URL must start with http:// or https://."

    limit = max(500, min(int(max_chars), MAX_WEB_CHARS_HARD))
    req = urllib.request.Request(
        url.strip(), headers={"User-Agent": USER_AGENT}, method="GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw_bytes = resp.read(512_000)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        return f"Error: HTTP {code} while fetching {url}"
    except (urllib.error.URLError, OSError) as exc:
        return f"Error: 네트워크 연결 실패(오프라인일 수 있습니다): {exc}"

    decoded = raw_bytes.decode("utf-8", errors="replace")
    if "html" in content_type.lower() or "<html" in decoded[:500].lower():
        title, body = extract_readable_text(decoded)
    else:
        title, body = "", decoded.strip()

    if len(body) > limit:
        body = body[:limit] + f"\n... [truncated at {limit} chars]"
    header = f"URL: {url}\nTitle: {title}\n" if title else f"URL: {url}\n"
    return f"{header}\n{body}" if body else f"{header}\n(no readable text extracted)"


def search_web_ddg(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo HTML endpoint."""
    cleaned = query.strip()
    if not cleaned:
        return "Error: query must not be empty."

    count = max(1, min(int(max_results), 8))
    encoded = urllib.parse.urlencode({"q": cleaned})
    url = f"https://html.duckduckgo.com/html/?{encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_html = resp.read(512_000).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        return f"Error: Search HTTP {code}"
    except (urllib.error.URLError, OSError) as exc:
        return f"Error: 웹 검색 연결 실패(오프라인일 수 있습니다): {exc}"

    items = parse_ddg_html_results(raw_html, max_results=count)
    if not items:
        return "No search results parsed (or blocked by search engine). Try fetch_url directly."

    lines: list[str] = [f"Search results for: {cleaned}"]
    for idx, item in enumerate(items, start=1):
        lines.append(
            f"{idx}. {item['title']}\n   URL: {item['url']}\n   {item['snippet']}"
        )
    return "\n".join(lines)

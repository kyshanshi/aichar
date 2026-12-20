"""Web search and page fetching using only httpx and the standard library.

- Search: queries fallback web search engines without requiring an account (HTML parsing may break if layouts change).
- Page fetch: allows only public http/https URLs. Resolves DNS first and rejects loopback, private, link-local, and reserved addresses
  to prevent SSRF via user-supplied URLs. Redirects are validated at each hop. Reads up to 1MB and truncates extracted plain text.
- Retries via `web.fallback_proxy` if a direct connection fails."""
from __future__ import annotations

import asyncio
import html
import ipaddress
import logging
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

log = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/130.0 Safari/537.36")
MAX_BYTES = 1_000_000
MAX_REDIRECTS = 4


class WebError(Exception):
    pass


async def is_public_url(url: str) -> bool:
    """Allow only http/https URLs whose hostname resolves exclusively to public IP addresses."""
    try:
        u = urlparse(url)
    except ValueError:
        return False
    if u.scheme not in ("http", "https") or not u.hostname:
        return False
    host = u.hostname.strip("[]").lower()
    if host in ("localhost",) or host.endswith((".local", ".localhost", ".internal", ".lan")):
        return False
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, u.port or (443 if u.scheme == "https" else 80),
                                                             type=socket.SOCK_STREAM)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved
                or ip.is_unspecified or (ip.version == 6 and ip.ipv4_mapped and not ip.ipv4_mapped.is_global)):
            return False
    return bool(infos)


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form", "iframe", "button", "select"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(raw: str) -> tuple[str, str]:
    """Convert HTML to (title, plain_text), stripping scripts, styles, and navigation and collapsing whitespace."""
    p = _Text()
    try:
        p.feed(raw)
    except Exception:  # Best-effort extraction for malformed HTML
        pass
    lines = [re.sub(r"[ \t\u3000\xa0]+", " ", ln).strip() for ln in "".join(p.parts).splitlines()]
    text = "\n".join(ln for ln in lines if len(ln) >= 2)
    return p.title.strip(), text


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


class WebClient:
    def __init__(self, *, timeout_s: float = 12.0, fallback_proxy: str = "", tavily_key: str = "",
                 transport: httpx.AsyncBaseTransport | None = None, check_public=None, clock=None) -> None:
        self._timeout = timeout_s
        self._fallback = fallback_proxy or None
        self._transport = transport  # Injected during tests
        self._check = check_public or is_public_url
        self._tavily_key = tavily_key  # Loaded from .env; never logged
        self._tavily_off_until = 0.0  # Skip Tavily until this timestamp after quota exhaustion or rate limiting
        self._now = clock or __import__("time").time

    def _client(self, proxy: str | None) -> httpx.AsyncClient:
        # Skip proxy when a mock transport is injected in tests, since httpx proxy settings bypass custom transports
        return httpx.AsyncClient(headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                                 timeout=self._timeout, trust_env=False,
                                 proxy=None if self._transport is not None else proxy, follow_redirects=False,
                                 transport=self._transport)

    async def _get(self, url: str, params: dict | None = None) -> httpx.Response:
        """HTTP GET with manual redirect following (validating each hop as public) and proxy fallback on direct failure."""
        last: Exception | None = None
        for proxy in ([None, self._fallback] if self._fallback else [None]):
            try:
                async with self._client(proxy) as c:
                    target, query = url, params
                    for _ in range(MAX_REDIRECTS + 1):
                        if not await self._check(target):
                            raise WebError("this address is not allowed (not a public address)")
                        r = await c.get(target, params=query)
                        if r.is_redirect and r.headers.get("location"):
                            target, query = urljoin(str(r.url), r.headers["location"]), None
                            if "captcha" in (urlparse(target).hostname or "") + urlparse(target).path:
                                # Abort on bot/CAPTCHA challenge without bypassing (search falls back to the next engine)
                                raise WebError("blocked by a captcha")
                            continue
                        return r
                    raise WebError("too many redirects")
            except WebError:
                raise
            except httpx.HTTPError as e:
                last = e
        raise WebError(f"could not open it: {type(last).__name__}")

    async def search(self, query: str, limit: int = 6) -> list[dict]:
        """Search the web and return [{title, url, snippet}], or an empty list if all engines fail.
        Uses Tavily first when an API key is configured, falling back to account-free web search engines on quota exhaustion or error."""
        engines = [self._search_bing]
        if self._tavily_key and self._now() >= self._tavily_off_until:
            engines.insert(0, self._search_tavily)
        for engine in engines:
            try:
                found = await engine(query, limit)
            except WebError as e:
                log.warning("%s failed: %s", engine.__name__, e)
                continue
            if found:
                return found
        return []

    async def _search_tavily(self, query: str, limit: int) -> list[dict]:
        """Tavily search API (POST api.tavily.com/search; one basic search uses 1 credit)."""
        r, err = None, None
        # Retry via proxy if direct connection to Tavily fails
        for proxy in ([None, self._fallback] if self._fallback else [None]):
            try:
                async with self._client(proxy) as c:
                    r = await c.post("https://api.tavily.com/search",
                                     headers={"Authorization": f"Bearer {self._tavily_key}"},
                                     json={"query": query, "max_results": limit, "search_depth": "basic",
                                           "include_answer": False})
                break
            except httpx.HTTPError as e:
                err = e
        if r is None:
            raise WebError(f"cannot reach Tavily: {type(err).__name__}") from err
        if r.status_code in (429, 432, 433):  # Rate-limited or out of quota: back off temporarily and fall back to web search engines
            self._tavily_off_until = self._now() + (6 * 3600 if r.status_code != 429 else 600)
            log.warning("Tavily quota exhausted or rate-limited (HTTP %d), falling back to web search engines", r.status_code)
            raise WebError(f"Tavily is unavailable (HTTP {r.status_code})")
        if r.status_code in (401, 403):
            self._tavily_off_until = self._now() + 6 * 3600
            log.warning("Tavily API key invalid or unauthorized (HTTP %d), falling back to web search engines", r.status_code)
            raise WebError(f"Tavily refused the request (HTTP {r.status_code})")
        if r.status_code >= 400:
            raise WebError(f"Tavily error (HTTP {r.status_code})")
        try:
            items = r.json().get("results") or []
        except ValueError as e:
            raise WebError("Tavily did not return JSON") from e
        return [{"title": str(x.get("title") or "")[:80], "url": str(x.get("url") or ""),
                 "snippet": re.sub(r"\s+", " ", str(x.get("content") or ""))[:300]}
                for x in items[:limit] if x.get("url")]

    async def _search_bing(self, query: str, limit: int) -> list[dict]:
        r = await self._get("https://www.bing.com/search", {"q": query, "setlang": "en"})
        out = []
        for block in re.findall(r'<li class="b_algo"(.*?)</li>', r.text, re.S):
            a = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
            if not a:
                continue
            snippet = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
            out.append({"title": _clean(a.group(2))[:80], "url": html.unescape(a.group(1)),
                        "snippet": _clean(snippet.group(1))[:200] if snippet else ""})
            if len(out) >= limit:
                break
        if not out:
            log.warning("Search engine returned no parseable results (possible layout change or rate limit) query=%s", query[:30])
        return out

    async def read(self, url: str, max_chars: int = 6000) -> tuple[str, str]:
        """Fetch a web page and return (title, first max_chars of body text)."""
        r = await self._get(url)
        if r.status_code >= 400:
            raise WebError(f"could not open it (HTTP {r.status_code})")
        ctype = r.headers.get("content-type", "")
        if "html" not in ctype and "text" not in ctype:
            raise WebError("not a web page (maybe an image or a file)")
        raw = r.content[:MAX_BYTES].decode(r.encoding or "utf-8", errors="replace")
        title, text = html_to_text(raw) if "html" in ctype else ("", raw)
        return title[:200], text[:max_chars]

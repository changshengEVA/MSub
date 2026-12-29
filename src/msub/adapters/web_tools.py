"""Zero-dependency web search (Tavily/Brave/SearXNG/DDG+Wikipedia) and SSRF-safe HTML fetch tools."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
import ipaddress
import json
import re
import socket
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from msub.adapters.config import WebToolsConfig

_MAX_FETCH_BYTES = 2 * 1024 * 1024
_MAX_REDIRECTS = 5
_USER_AGENT = "Mozilla/5.0 (compatible; MSubBot/1.0; +https://github.com/msub)"
_BLOCK_TAGS = frozenset(
    {"p", "div", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "article", "section", "hr"}
)
_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "iframe", "nav", "footer", "meta", "link"})
_DISALLOWED_HOSTS = frozenset({"localhost", "metadata.google.internal"})
_DISALLOWED_SUFFIXES = (".localhost", ".local", ".internal")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SP_RE = re.compile(r"[ \t\f\v]+")
_EMBEDDED_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
_CHARSET_RE = re.compile(r"charset=[\"']?([A-Za-z0-9_.-]+)", re.IGNORECASE)


class WebToolError(RuntimeError):
    """Sanitized web search or fetch error."""


@dataclass(frozen=True)
class WebSearchResult:
    """Normalized single search result item."""

    title: str
    url: str
    snippet: str


def _is_disallowed_ip(ip_str: str) -> bool:
    clean = str(ip_str or "").strip()
    if "%" in clean:
        clean = clean.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _default_dns_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            ip = sockaddr[0]
            if ip not in ips:
                ips.append(ip)
    return ips


def validate_public_http_url(
    raw_url: str,
    *,
    dns_resolver: Callable[[str, int], Sequence[str]] | None = None,
    check_dns: bool = True,
    has_proxy: bool = False,
) -> str:
    """Validate that raw_url is a safe public http(s) URL (blocking SSRF targets)."""
    url = str(raw_url or "").strip()
    if not url or any(ord(ch) <= 32 for ch in url):
        raise WebToolError("无效的 URL 格式")
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise WebToolError(f"仅支持 http/https 协议，已拒绝：{parsed.scheme or '空'}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise WebToolError("URL 缺少主机名")
    if parsed.username is not None or parsed.password is not None:
        raise WebToolError("安全限制：URL 不得包含用户名或密码")
    try:
        port = parsed.port
    except ValueError:
        raise WebToolError("URL 端口无效") from None
    if port is not None and not (1 <= port <= 65535):
        raise WebToolError("URL 端口超出有效范围")

    if host in _DISALLOWED_HOSTS or host.endswith(_DISALLOWED_SUFFIXES):
        raise WebToolError("安全限制：禁止访问本地或内网地址")

    stripped_host = host.split("%", 1)[0]
    is_literal_ip = False
    try:
        ipaddress.ip_address(stripped_host)
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        if _is_disallowed_ip(stripped_host):
            raise WebToolError("安全限制：禁止访问本地或内网地址")
        return url

    if check_dns:
        eff_port = port if port is not None else (443 if parsed.scheme.lower() == "https" else 80)
        resolver = dns_resolver if dns_resolver is not None else _default_dns_resolver
        try:
            ips = list(resolver(host, eff_port))
        except socket.gaierror:
            if has_proxy and dns_resolver is None:
                return url
            raise WebToolError(f"域名解析失败：{host}") from None
        except OSError:
            raise WebToolError(f"域名解析失败：{host}") from None
        for ip_str in ips:
            if _is_disallowed_ip(ip_str):
                raise WebToolError("安全限制：目标域名解析到本地或内网地址")

    return url


class _SafeRedirectHandler(HTTPRedirectHandler):
    """Redirect handler validating every hop against SSRF rules before connecting."""

    def __init__(
        self,
        *,
        dns_resolver: Callable[[str, int], Sequence[str]] | None = None,
        has_proxy: bool = False,
        max_redirects: int = _MAX_REDIRECTS,
    ) -> None:
        super().__init__()
        self._dns_resolver = dns_resolver
        self._has_proxy = has_proxy
        self._max_redirects = max_redirects
        self._hops = 0

    def redirect_request(self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Request | None:
        self._hops += 1
        if self._hops > self._max_redirects:
            raise WebToolError(f"重定向次数超过上限（{_MAX_REDIRECTS} 次）")
        target = urljoin(req.full_url, str(newurl or "").strip())
        validate_public_http_url(
            target,
            dns_resolver=self._dns_resolver,
            check_dns=True,
            has_proxy=self._has_proxy,
        )
        return super().redirect_request(req, fp, code, msg, headers, target)


def _decode_bytes(raw: bytes, content_type: str) -> str:
    m = _CHARSET_RE.search(content_type or "")
    charset = m.group(1).strip() if m else "utf-8"
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


class _PageTextExtractor(HTMLParser):
    """Extracts page <title> (even inside <head>) and clean readable body text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_head = False
        self._in_title = False
        self._title_parts: list[str] = []
        self._body_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "head":
            self._in_head = True
            return
        if t == "title":
            self._in_title = True
            return
        if t in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and not self._in_head:
            if t == "li":
                self._body_parts.append("\n• ")
            elif t in _BLOCK_TAGS:
                self._body_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "head":
            self._in_head = False
            return
        if t == "title":
            self._in_title = False
            return
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth == 0 and not self._in_head and t in _BLOCK_TAGS:
            self._body_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._skip_depth == 0 and not self._in_head:
            self._body_parts.append(data)

    def get_title_and_text(self) -> tuple[str, str]:
        title = _MULTI_SP_RE.sub(" ", "".join(self._title_parts)).strip()
        raw = "".join(self._body_parts).replace("\r\n", "\n").replace("\r", "\n")
        lines = [_MULTI_SP_RE.sub(" ", ln).strip() for ln in raw.split("\n")]
        cleaned = "\n".join(lines)
        cleaned = _MULTI_NL_RE.sub("\n\n", cleaned).strip()
        return title, cleaned


def extract_html_title_and_text(raw_html: str) -> tuple[str, str]:
    """Return (title, readable_text) stripped of scripts, styles, nav, and footer chrome."""
    parser = _PageTextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.get_title_and_text()


def _unwrap_ddg_href(href: str) -> str:
    clean = str(href or "").strip()
    if clean.startswith("//"):
        clean = "https:" + clean
    parsed = urlsplit(clean)
    if "duckduckgo.com" in (parsed.hostname or "").lower() and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = (qs.get("uddg") or [""])[0].strip()
        if uddg:
            return uddg
    return clean


class _DDGHtmlParser(HTMLParser):
    def __init__(self, limit: int = 6) -> None:
        super().__init__(convert_charrefs=True)
        self._limit = max(1, int(limit))
        self.results: list[WebSearchResult] = []
        self._cur_href: str | None = None
        self._cur_title_parts: list[str] = []
        self._cur_snippet_parts: list[str] = []
        self._in_title = False
        self._in_snippet = False
        self._snippet_depth = 0
        self._pending_title: str = ""
        self._pending_url: str = ""

    def _flush_pending(self) -> None:
        if self._pending_title and self._pending_url and len(self.results) < self._limit:
            snip = _MULTI_SP_RE.sub(" ", "".join(self._cur_snippet_parts)).strip()
            self.results.append(
                WebSearchResult(
                    title=self._pending_title,
                    url=self._pending_url,
                    snippet=snip,
                )
            )
        self._pending_title = ""
        self._pending_url = ""
        self._cur_snippet_parts = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())

        if t == "a" and "result__a" in classes:
            self._flush_pending()
            self._in_title = True
            self._cur_href = _unwrap_ddg_href(attr_map.get("href", ""))
            self._cur_title_parts = []
            return

        if "result__snippet" in classes and self._pending_url:
            self._in_snippet = True
            self._snippet_depth = 1
            self._cur_snippet_parts = []
            return

        if self._in_snippet and t not in ("br", "img", "hr"):
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._in_title:
            self._in_title = False
            title = _MULTI_SP_RE.sub(" ", "".join(self._cur_title_parts)).strip()
            if title and self._cur_href and self._cur_href.startswith(("http://", "https://")):
                self._pending_title = title
                self._pending_url = self._cur_href
            self._cur_href = None
            self._cur_title_parts = []
            return

        if self._in_snippet:
            self._snippet_depth -= 1
            if self._snippet_depth <= 0:
                self._in_snippet = False
                self._flush_pending()

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_title:
            self._cur_title_parts.append(data)
        elif self._in_snippet:
            self._cur_snippet_parts.append(data)

    def finalize(self) -> list[WebSearchResult]:
        self._flush_pending()
        return self.results[: self._limit]


def parse_ddg_html(raw_html: str, *, limit: int = 6) -> list[WebSearchResult]:
    """Parse DuckDuckGo HTML search response into normalized WebSearchResult items."""
    parser = _DDGHtmlParser(limit=limit)
    parser.feed(raw_html)
    parser.close()
    return parser.finalize()


def _http_request_sync(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    *,
    proxy_url: str | None = None,
    timeout: float = 20.0,
    max_bytes: int = _MAX_FETCH_BYTES,
    ssrf_guard: bool = False,
    dns_resolver: Callable[[str, int], Sequence[str]] | None = None,
) -> tuple[int, str, bytes, str]:
    handlers: list[Any] = []
    if proxy_url:
        handlers.append(ProxyHandler({"http": proxy_url, "https": proxy_url}))
    if ssrf_guard:
        handlers.append(_SafeRedirectHandler(dns_resolver=dns_resolver, has_proxy=bool(proxy_url)))
    opener = build_opener(*handlers)
    req_headers = {"User-Agent": _USER_AGENT, **dict(headers)}
    req = Request(url, data=body, headers=req_headers, method=method.upper())
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            ctype = str(resp.headers.get("Content-Type") or "")
            final_url = str(resp.geturl() or url)
            raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raw = raw[:max_bytes]
            return status, ctype, raw, final_url
    except HTTPError as exc:
        try:
            ctype = str(exc.headers.get("Content-Type") or "") if exc.headers else ""
            raw = exc.read(65536)
            return int(exc.code), ctype, raw, url
        finally:
            exc.close()
    except WebToolError:
        raise
    except (URLError, TimeoutError, OSError) as exc:
        raise WebToolError(f"网络请求失败：{type(exc).__name__}") from None


def _strip_html_tags(text: str) -> str:
    _, cleaned = extract_html_title_and_text(f"<body>{text}</body>")
    return cleaned


class WebToolSuite:
    """Async web search and SSRF-safe webpage reading tools."""

    def __init__(
        self,
        config: WebToolsConfig | None = None,
        *,
        sleep: Callable[[int], Awaitable[None]] | None = None,
        http_request_fn: Callable[[str, str, Mapping[str, str], bytes | None], tuple[int, str, bytes, str]] | None = None,
        dns_resolver: Callable[[str, int], Sequence[str]] | None = None,
    ) -> None:
        self._config = config if config is not None else WebToolsConfig()
        self._sleep = sleep
        self._http_request_fn = http_request_fn
        self._dns_resolver = dns_resolver

    async def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        body: bytes | None = None,
        ssrf_guard: bool = False,
    ) -> tuple[int, str, bytes, str]:
        hdrs = dict(headers) if headers else {}
        if self._http_request_fn is not None:
            return await asyncio.to_thread(self._http_request_fn, method, url, hdrs, body)
        return await asyncio.to_thread(
            _http_request_sync,
            method,
            url,
            hdrs,
            body,
            proxy_url=self._config.proxy_url,
            timeout=self._config.timeout,
            max_bytes=_MAX_FETCH_BYTES,
            ssrf_guard=ssrf_guard,
            dns_resolver=self._dns_resolver,
        )

    def _select_provider(self) -> str:
        choice = self._config.provider
        if choice != "auto":
            return choice
        if self._config.tavily_api_key:
            return "tavily"
        if self._config.brave_api_key:
            return "brave"
        if self._config.searxng_url:
            return "searxng"
        return "ddg"

    async def _search_tavily(self, query: str, limit: int) -> tuple[list[WebSearchResult], str | None, str]:
        if not self._config.tavily_api_key:
            raise WebToolError("未配置 MSUB_TAVILY_API_KEY")
        payload = {
            "api_key": self._config.tavily_api_key,
            "query": query,
            "max_results": limit,
            "include_answer": True,
            "search_depth": "basic",
        }
        status, ctype, raw, _ = await self._request(
            "POST",
            "https://api.tavily.com/search",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )
        if status >= 400:
            raise WebToolError(f"Tavily 搜索 HTTP {status}")
        obj = json.loads(_decode_bytes(raw, ctype))
        answer = str(obj.get("answer") or "").strip() or None
        results: list[WebSearchResult] = []
        for item in (obj.get("results") or [])[:limit]:
            if not isinstance(item, dict):
                continue
            results.append(
                WebSearchResult(
                    title=str(item.get("title") or "(无标题)").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=str(item.get("content") or "").strip(),
                )
            )
        return results, answer, "Tavily"

    async def _search_brave(self, query: str, limit: int) -> tuple[list[WebSearchResult], str | None, str]:
        if not self._config.brave_api_key:
            raise WebToolError("未配置 MSUB_BRAVE_API_KEY")
        url = "https://api.search.brave.com/res/v1/web/search?" + urlencode({"q": query, "count": str(limit)})
        status, ctype, raw, _ = await self._request(
            "GET",
            url,
            headers={
                "X-Subscription-Token": self._config.brave_api_key,
                "Accept": "application/json",
            },
        )
        if status >= 400:
            raise WebToolError(f"Brave 搜索 HTTP {status}")
        obj = json.loads(_decode_bytes(raw, ctype))
        web = obj.get("web") if isinstance(obj.get("web"), dict) else {}
        results: list[WebSearchResult] = []
        for item in (web.get("results") or [])[:limit]:
            if not isinstance(item, dict):
                continue
            results.append(
                WebSearchResult(
                    title=str(item.get("title") or "(无标题)").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=_strip_html_tags(str(item.get("description") or "")),
                )
            )
        return results, None, "Brave"

    async def _search_searxng(self, query: str, limit: int) -> tuple[list[WebSearchResult], str | None, str]:
        if not self._config.searxng_url:
            raise WebToolError("未配置 MSUB_SEARXNG_URL")
        url = f"{self._config.searxng_url}/search?" + urlencode({"q": query, "format": "json"})
        status, ctype, raw, _ = await self._request(
            "GET",
            url,
            headers={"Accept": "application/json"},
        )
        if status >= 400:
            raise WebToolError(f"SearXNG 搜索 HTTP {status}")
        obj = json.loads(_decode_bytes(raw, ctype))
        results: list[WebSearchResult] = []
        for item in (obj.get("results") or [])[:limit]:
            if not isinstance(item, dict):
                continue
            results.append(
                WebSearchResult(
                    title=str(item.get("title") or "(无标题)").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=_strip_html_tags(str(item.get("content") or "")),
                )
            )
        return results, None, "SearXNG"

    async def _search_wikipedia(self, query: str, limit: int, lang: str = "zh") -> list[WebSearchResult]:
        params = urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": str(limit),
            }
        )
        url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
        status, ctype, raw, _ = await self._request(
            "GET",
            url,
            headers={"Accept": "application/json"},
        )
        if status != 200:
            return []
        obj = json.loads(_decode_bytes(raw, ctype))
        q_obj = obj.get("query") if isinstance(obj.get("query"), dict) else {}
        out: list[WebSearchResult] = []
        for item in (q_obj.get("search") or [])[:limit]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            page_url = f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe=':_()-')}"
            out.append(
                WebSearchResult(
                    title=title,
                    url=page_url,
                    snippet=_strip_html_tags(str(item.get("snippet") or "")),
                )
            )
        return out

    async def _search_zero_key(self, query: str, limit: int) -> tuple[list[WebSearchResult], str | None, str]:
        ddg_url = "https://html.duckduckgo.com/html/?" + urlencode({"q": query})
        try:
            status, ctype, raw, _ = await self._request(
                "GET",
                ddg_url,
                headers={"Accept": "text/html"},
            )
            if status == 200:
                items = parse_ddg_html(_decode_bytes(raw, ctype), limit=limit)
                if items:
                    return items, None, "DuckDuckGo"
        except (WebToolError, ValueError):
            pass

        for lang in ("zh", "en"):
            try:
                wiki_items = await self._search_wikipedia(query, limit, lang=lang)
                if wiki_items:
                    return wiki_items, None, f"Wikipedia({lang})"
            except (WebToolError, ValueError):
                continue
        return [], None, "DuckDuckGo/Wikipedia"

    async def search(self, arg: str, _meta: dict[str, Any] | None = None) -> str:
        raw = str(arg or "").strip()
        if not raw:
            return "搜索关键词为空，请提供要检索的问题或关键词。"
        query = raw
        limit = self._config.max_results
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    query = str(obj.get("query") or obj.get("q") or "").strip()
                    if obj.get("max_results") is not None:
                        limit = max(1, min(15, int(obj["max_results"])))
            except (TypeError, ValueError):
                pass
        if not query:
            return "搜索关键词为空，请提供要检索的问题或关键词。"

        provider = self._select_provider()
        if provider == "tavily":
            results, answer, label = await self._search_tavily(query, limit)
        elif provider == "brave":
            results, answer, label = await self._search_brave(query, limit)
        elif provider == "searxng":
            results, answer, label = await self._search_searxng(query, limit)
        else:
            results, answer, label = await self._search_zero_key(query, limit)

        if not results and not answer:
            return f"联网搜索『{query}』（{label}）未找到相关结果。"

        lines = [f"联网搜索『{query}』（来源：{label}，共 {len(results)} 条）："]
        if answer:
            lines.append(f"摘要：{answer}")
        for idx, item in enumerate(results, start=1):
            lines.append(f"- [{idx}] {item.title} — {item.url}")
            if item.snippet:
                snip = item.snippet[:220] + ("…" if len(item.snippet) > 220 else "")
                lines.append(f"  摘要：{snip}")
        if results:
            lines.append("（如需精读某页全文，可继续调用 web_fetch 传入对应 URL）")
        return "\n".join(lines)

    async def fetch(self, arg: str, _meta: dict[str, Any] | None = None) -> str:
        raw = str(arg or "").strip()
        if not raw:
            return "请提供要抓取的 http(s) 网页链接。"
        url = ""
        max_chars = self._config.max_fetch_chars
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    url = str(obj.get("url") or "").strip()
                    if obj.get("max_chars") is not None:
                        max_chars = max(500, min(20000, int(obj["max_chars"])))
            except (TypeError, ValueError):
                pass
        if not url:
            m = _EMBEDDED_URL_RE.search(raw)
            if m is not None:
                url = m.group(0).rstrip(".,;:。，；：")
            else:
                url = raw

        check_dns = self._http_request_fn is None or self._dns_resolver is not None
        safe_url = validate_public_http_url(
            url,
            dns_resolver=self._dns_resolver,
            check_dns=check_dns,
            has_proxy=bool(self._config.proxy_url),
        )

        status, content_type, body, final_url = await self._request(
            "GET",
            safe_url,
            headers={"Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5"},
            ssrf_guard=True,
        )
        if final_url and final_url != safe_url:
            validate_public_http_url(
                final_url,
                dns_resolver=self._dns_resolver,
                check_dns=check_dns,
                has_proxy=bool(self._config.proxy_url),
            )
        if status >= 400:
            raise WebToolError(f"网页抓取失败：HTTP {status}（{final_url or safe_url}）")

        mime = (content_type.split(";", 1)[0] if content_type else "").strip().lower()
        is_html = mime in ("text/html", "application/xhtml+xml", "")
        is_json = mime == "application/json" or mime.endswith("+json")
        is_text = mime.startswith("text/") or mime in ("application/xml", "text/xml")
        if not (is_html or is_json or is_text):
            return f"不支持的网页内容类型：{mime or 'unknown'}（URL：{final_url or safe_url}）"

        decoded = _decode_bytes(body, content_type)
        title = ""
        if is_html:
            title, text = extract_html_title_and_text(decoded)
        elif is_json:
            try:
                text = json.dumps(json.loads(decoded), ensure_ascii=False, indent=2)
            except ValueError:
                text = decoded.strip()
        else:
            text = decoded.strip()

        truncated = False
        if len(text) > max_chars:
            text = text[:max_chars].rstrip()
            truncated = True

        out = [f"网页精读：{title or '(无标题)'}", f"URL: {final_url or safe_url}", ""]
        out.append(text if text else "(未提取到可读正文)")
        if truncated:
            out.append(f"\n…（正文已截断至前 {max_chars} 字）")
        return "\n".join(out)

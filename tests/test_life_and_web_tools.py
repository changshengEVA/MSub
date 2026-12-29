"""Offline unit and closed-loop tests for web_search/fetch, calendar/todo, and weather tools."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, build_opener

import pytest

from msub.adapters import (
    GMAIL_READONLY_SCOPE,
    GOOGLE_CALENDAR_SCOPE,
    CalendarConfig,
    CalendarToolSuite,
    GmailConfig,
    GmailOAuthManager,
    LabConfig,
    WeatherConfig,
    WeatherTool,
    WebToolError,
    WebToolSuite,
    WebToolsConfig,
    extract_html_title_and_text,
    parse_ddg_html,
    validate_public_http_url,
)
from msub.core import UnconsciousContainer, VirtualClock
from msub.lab import LabSession
from msub.subsystems import ActionSubsystem, ReasoningSubsystem, TextSensorySubsystem


class _ScriptedBackend:
    def __init__(self, scripts: list[str]) -> None:
        self._scripts = list(scripts)
        self.requests: list[Any] = []

    async def stream(self, request: Any):
        idx = len(self.requests)
        self.requests.append(request)
        if idx < len(self._scripts):
            yield self._scripts[idx]


def test_web_search_providers_auto_selection_and_ddg_html_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) LabConfig.public() never leaks API keys.
    for key in ("MSUB_TAVILY_API_KEY", "MSUB_BRAVE_API_KEY", "MSUB_SEARXNG_URL", "MSUB_WEB_SEARCH_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MSUB_TAVILY_API_KEY=tvly-secret-token\n"
        "MSUB_BRAVE_API_KEY=brave-secret-token\n"
        "MSUB_SEARXNG_URL=https://search.example.org\n",
        encoding="utf-8",
    )
    cfg = LabConfig.load(env_file)
    pub_str = json.dumps(cfg.public())
    assert "tvly-secret-token" not in pub_str
    assert "brave-secret-token" not in pub_str
    assert cfg.public()["web"]["tavily_configured"] is True
    assert cfg.public()["web"]["brave_configured"] is True
    assert cfg.public()["web"]["searxng_configured"] is True

    # 2) Tavily search (answer + results).
    def _fake_tavily(method: str, url: str, headers: dict, body: bytes | None):
        assert method == "POST"
        assert url == "https://api.tavily.com/search"
        payload = json.loads(body.decode("utf-8")) if body else {}
        assert payload["api_key"] == "tvly-secret-token"
        resp = {
            "answer": "三苏祠位于四川眉山。",
            "results": [
                {"title": "三苏祠简介", "url": "https://example.com/sansu", "content": "纪念三苏父子的博物馆。"}
            ],
        }
        return 200, "application/json", json.dumps(resp).encode("utf-8"), url

    tavily_suite = WebToolSuite(
        WebToolsConfig(provider="auto", tavily_api_key="tvly-secret-token"),
        http_request_fn=_fake_tavily,
    )
    out_tavily = asyncio.run(tavily_suite.search("三苏祠"))
    assert "Tavily" in out_tavily
    assert "三苏祠位于四川眉山" in out_tavily
    assert "https://example.com/sansu" in out_tavily

    # 3) Brave search (X-Subscription-Token).
    def _fake_brave(method: str, url: str, headers: dict, _body: bytes | None):
        assert method == "GET"
        assert headers["X-Subscription-Token"] == "brave-secret-token"
        resp = {
            "web": {
                "results": [
                    {"title": "Brave Hit", "url": "https://example.org/b", "description": "<b>Bold</b> snippet"}
                ]
            }
        }
        return 200, "application/json", json.dumps(resp).encode("utf-8"), url

    brave_suite = WebToolSuite(
        WebToolsConfig(provider="auto", brave_api_key="brave-secret-token"),
        http_request_fn=_fake_brave,
    )
    out_brave = asyncio.run(brave_suite.search("brave query"))
    assert "Brave" in out_brave
    assert "Bold snippet" in out_brave

    # 4) SearXNG search.
    def _fake_searxng(method: str, url: str, _headers: dict, _body: bytes | None):
        assert "format=json" in url
        resp = {
            "results": [
                {"title": "SearX Item", "url": "https://example.net/s", "content": "Local metasearch hit"}
            ]
        }
        return 200, "application/json", json.dumps(resp).encode("utf-8"), url

    searx_suite = WebToolSuite(
        WebToolsConfig(provider="auto", searxng_url="https://search.example.org"),
        http_request_fn=_fake_searxng,
    )
    out_searx = asyncio.run(searx_suite.search("self hosted"))
    assert "SearXNG" in out_searx
    assert "SearX Item" in out_searx

    # 5) Zero-key DuckDuckGo HTML parsing (unwrapping uddg redirect) & Wikipedia fallback.
    ddg_html = """
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F&amp;rut=1">Python 文档</a>
      <a class="result__snippet">Python 官方标准库 <b>参考手册</b>。</a>
    </div>
    """
    parsed = parse_ddg_html(ddg_html, limit=5)
    assert len(parsed) == 1
    assert parsed[0].title == "Python 文档"
    assert parsed[0].url == "https://docs.python.org/3/"
    assert "参考手册" in parsed[0].snippet

    def _fake_ddg_empty_then_wiki(_method: str, url: str, _headers: dict, _body: bytes | None):
        if "duckduckgo.com" in url:
            return 200, "text/html", b"<html><body>no results</body></html>", url
        if "zh.wikipedia.org" in url:
            resp = {
                "query": {
                    "search": [
                        {"title": "眉山", "snippet": "四川省<span>地级市</span>"}
                    ]
                }
            }
            return 200, "application/json", json.dumps(resp).encode("utf-8"), url
        raise AssertionError(f"Unexpected URL: {url}")

    zk_suite = WebToolSuite(WebToolsConfig(provider="auto"), http_request_fn=_fake_ddg_empty_then_wiki)
    out_zk = asyncio.run(zk_suite.search("眉山"))
    assert "Wikipedia(zh)" in out_zk
    assert "https://zh.wikipedia.org/wiki/" in out_zk


def test_web_fetch_html_extraction_and_ssrf_redirect_protection() -> None:
    # 1) HTML extraction captures <title> inside <head> while stripping chrome/scripts/styles.
    sample_html = """
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="utf-8" />
        <title>示例文章标题</title>
        <style>body { color: red; }</style>
        <script>console.log("secret")</script>
      </head>
      <body>
        <nav>首页 | 导航栏</nav>
        <article>
          <h1>主标题</h1>
          <p>第一段正文 &amp; 内容。</p>
          <ul><li>条目一</li><li>条目二</li></ul>
        </article>
        <footer>版权所有 2026</footer>
      </body>
    </html>
    """
    title, text = extract_html_title_and_text(sample_html)
    assert title == "示例文章标题"
    assert "secret" not in text
    assert "导航栏" not in text
    assert "版权所有" not in text
    assert "第一段正文 & 内容。" in text
    assert "• 条目一" in text

    # 2) SSRF blocking on literal private/loopback/link-local/scheme & DNS resolution.
    blocked_urls = [
        "http://127.0.0.1:8765/api/state",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.1/admin",
        "http://[::1]:8080/",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https://user:pass@example.com/x",
    ]
    for bad in blocked_urls:
        with pytest.raises(WebToolError):
            validate_public_http_url(bad, dns_resolver=lambda _h, _p: ["93.184.216.34"])

    with pytest.raises(WebToolError):
        validate_public_http_url(
            "https://rebind.example.com/",
            dns_resolver=lambda _h, _p: ["10.0.0.5"],
        )

    # 3) Redirect to internal IP must be rejected; normal public HTML fetches & truncates cleanly.
    def _fake_redirect(_m: str, url: str, _h: dict, _b: bytes | None):
        if "redirect-bad" in url:
            return 200, "text/html", b"<html>secret</html>", "http://127.0.0.1:8765/api/state"
        if "binary" in url:
            return 200, "application/pdf", b"%PDF-1.4", url
        return 200, "text/html; charset=utf-8", sample_html.encode("utf-8"), url

    suite = WebToolSuite(
        WebToolsConfig(max_fetch_chars=500),
        http_request_fn=_fake_redirect,
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
    )
    with pytest.raises(WebToolError):
        asyncio.run(suite.fetch("https://example.com/redirect-bad"))

    bin_res = asyncio.run(suite.fetch("https://example.com/binary"))
    assert "不支持的网页内容类型" in bin_res

    ok_res = asyncio.run(suite.fetch("https://example.com/article"))
    assert "网页精读：示例文章标题" in ok_res
    assert "第一段正文 & 内容。" in ok_res

    # Truncation limit works via JSON input.
    long_html = f"<html><head><title>Long</title></head><body><p>{'A' * 1200}</p></body></html>"
    long_suite = WebToolSuite(
        WebToolsConfig(max_fetch_chars=600),
        http_request_fn=lambda _m, u, _h, _b: (200, "text/html", long_html.encode("utf-8"), u),
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
    )
    trunc_res = asyncio.run(long_suite.fetch('{"url": "https://example.com/long", "max_chars": 500}'))
    assert "已截断至前 500 字" in trunc_res


def test_calendar_local_dual_store_natural_parsing_conflicts_and_done(tmp_path: Path) -> None:
    tz = timezone(timedelta(hours=8))
    base_dt = datetime(2026, 12, 28, 14, 15, 0, tzinfo=tz)  # Monday

    suite = CalendarToolSuite(LabConfig(), data_dir=tmp_path, now_fn=lambda: base_dt)

    async def _run_local() -> None:
        # 1) Natural relative time: "明天下午3点半 项目评审"
        r1 = await suite.add("明天下午3点半 项目评审")
        assert "[id=cal:1]" in r1
        assert "2026-12-29" in r1 and "15:30" in r1

        # 2) Overlapping range triggers conflict alert!
        r2 = await suite.add("2026-12-29 15:00-16:00 | 架构讨论 | 302会议室")
        assert "[id=cal:2]" in r2
        assert "⚠️ 时间冲突提醒" in r2
        assert "cal:1" in r2

        # 3) All-day date event & upcoming/in-progress/overdue events
        r3 = await suite.add("2026-12-30 | 元旦前体检")
        assert "全天" in r3

        r4 = await suite.add("2026-12-28 15:00 | 站会")
        assert "[id=cal:4]" in r4

        r5 = await suite.add("2026-12-28 14:00-14:45 | 正在评审")
        assert "[id=cal:5]" in r5

        # 4) Todo item
        r_todo = await suite.add("todo | 周五前交周报")
        assert "[id=cal:6]" in r_todo

        r_overdue = await suite.add("2026-12-28 12:00 | 午饭前寄快递")
        assert "[id=cal:7]" in r_overdue

        today_view = await suite.upcoming("today")
        assert "站会" in today_view and "[还有 45 分钟]" in today_view
        assert "正在评审" in today_view and "[进行中]" in today_view
        assert "午饭前寄快递" in today_view and "[已逾期" in today_view
        assert "项目评审" not in today_view

        tmr_view = await suite.upcoming("tomorrow")
        assert "项目评审" in tmr_view and "架构讨论" in tmr_view

        todos_view = await suite.upcoming("todos")
        assert "周五前交周报" in todos_view
        assert "项目评审" not in todos_view

        agenda_path = tmp_path / "memory" / "calendar" / "AGENDA.md"
        assert agenda_path.is_file()
        agenda_text = agenda_path.read_text(encoding="utf-8")
        assert "## 日程安排" in agenda_text
        assert "## 待办事项 (Todos)" in agenda_text
        assert "架构讨论" in agenda_text

        # Complete & cancel items
        d1 = await suite.done("cal:6")
        assert "已完成" in d1
        d2 = await suite.done("cancel:架构讨论")
        assert "已取消" in d2
        assert "已完成/已取消" in agenda_path.read_text(encoding="utf-8")

    asyncio.run(_run_local())

    # 5) Optional Google Calendar v3 backend + OAuth scope upgrade
    g_dir = tmp_path / "gcal_env"
    tok_path = g_dir / "gmail" / "token.json"
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok_path.write_text(
        json.dumps(
            {
                "access_token": "tok-ro",
                "expires_at": time.time() + 3600.0,
                "scope": GMAIL_READONLY_SCOPE,
            }
        ),
        encoding="utf-8",
    )
    seen_scopes: list[str] = []
    gcal_calls: list[tuple[str, str, dict | None]] = []

    def _fake_oauth_post(_url: str, fields: dict[str, str]) -> dict[str, Any]:
        return {
            "access_token": "tok-gcal",
            "refresh_token": "ref-gcal",
            "expires_in": 3600,
            "scope": f"{GMAIL_READONLY_SCOPE} {GOOGLE_CALENDAR_SCOPE}",
        }

    def _fake_browser(auth_url: str) -> bool:
        qs = parse_qs(urlsplit(auth_url).query)
        seen_scopes.append(qs["scope"][0])
        opener = build_opener(ProxyHandler({}))
        with opener.open(f"{qs['redirect_uri'][0]}?code=gc&state={qs['state'][0]}", timeout=5.0) as r:
            assert r.status == 200
        return True

    def _fake_gcal(method: str, url: str, token: str, payload: dict | None) -> dict[str, Any]:
        assert token == "tok-gcal"
        gcal_calls.append((method, url, payload))
        if method == "POST":
            return {"id": "gcal_ev_123"}
        if method == "GET":
            return {
                "items": [
                    {
                        "id": "gcal_remote_99",
                        "summary": "远端同步会议",
                        "location": "线上",
                        "start": {"dateTime": "2026-12-29T10:00:00+08:00"},
                        "end": {"dateTime": "2026-12-29T11:00:00+08:00"},
                    }
                ]
            }
        return {}

    async def _run_gcal() -> None:
        cfg = LabConfig(
            gmail=GmailConfig("cid", "sec", token_path=tok_path, auth_timeout=10.0),
            calendar=CalendarConfig(backend="gcal", gcal_calendar_id="primary"),
        )
        g_suite = CalendarToolSuite(
            cfg,
            data_dir=g_dir,
            now_fn=lambda: base_dt,
            gcal_http_fn=_fake_gcal,
        )
        g_suite._oauth = GmailOAuthManager(
            cfg.gmail,  # type: ignore[arg-type]
            tok_path,
            http_post_form=_fake_oauth_post,
            open_browser=_fake_browser,
        )
        res_add = await g_suite.add("2026-12-29 14:00 | 团队例会")
        assert "gcal=gcal_ev_123" in res_add
        assert len(seen_scopes) == 1 and GOOGLE_CALENDAR_SCOPE in seen_scopes[0]
        assert any(m == "POST" and "/events" in u for m, u, _ in gcal_calls)

        res_up = await g_suite.upcoming("7d")
        assert "远端同步会议" in res_up
        assert "团队例会" in res_up

    asyncio.run(_run_gcal())


def test_weather_tool_chinese_suffix_fallback_cache_and_life_alerts() -> None:
    calls: list[str] = []

    def _fake_get(url: str) -> dict[str, Any]:
        calls.append(url)
        if "geocoding-api.open-meteo.com" in url:
            qs = parse_qs(urlsplit(url).query)
            name = (qs.get("name") or [""])[0]
            if name == "成都市":
                return {}  # Force suffix fallback -> "成都"
            if name == "成都":
                return {
                    "results": [
                        {
                            "name": "成都",
                            "admin1": "四川省",
                            "country": "中国",
                            "latitude": 30.57,
                            "longitude": 104.06,
                        }
                    ]
                }
            return {}
        if "api.open-meteo.com/v1/forecast" in url:
            return {
                "timezone": "Asia/Shanghai",
                "current": {
                    "temperature_2m": 16.5,
                    "apparent_temperature": 15.0,
                    "relative_humidity_2m": 82,
                    "precipitation": 0.4,
                    "weather_code": 61,
                    "wind_speed_10m": 12.3,
                },
                "daily": {
                    "time": ["2026-12-28", "2026-12-29", "2026-12-30"],
                    "weather_code": [61, 3, 1],
                    "temperature_2m_max": [18.0, 11.5, 13.0],
                    "temperature_2m_min": [9.0, 3.0, 4.0],
                    "precipitation_probability_max": [80, 20, 10],
                    "precipitation_sum": [6.5, 0.0, 0.0],
                },
            }
        raise AssertionError(f"Unexpected URL: {url}")

    tool = WeatherTool(WeatherConfig(default_city="成都市"), http_get_json=_fake_get)

    async def _run() -> None:
        # 1) Empty query uses default_city="成都市", triggers fallback to "成都" and emits alerts.
        r1 = await tool.query("")
        assert "成都，四川省，中国" in r1
        assert "小雨" in r1
        assert "☔" in r1
        assert "🌡️ 骤降温预警" in r1
        assert "6.5°C" in r1

        geo_calls_after_first = sum(1 for u in calls if "geocoding-api" in u)
        assert geo_calls_after_first == 2  # "成都市" miss + "成都" hit

        # 2) Second query hits LRU geocode cache (0 extra geocoding calls).
        r2 = await tool.query("成都市 2天")
        assert "2026-12-29" in r2 and "2026-12-30" not in r2
        geo_calls_after_second = sum(1 for u in calls if "geocoding-api" in u)
        assert geo_calls_after_second == 2

        # 3) Direct coordinates skip geocoding completely.
        r3 = await tool.query("30.57,104.06")
        assert "30.57, 104.06" in r3
        assert sum(1 for u in calls if "geocoding-api" in u) == 2

    asyncio.run(_run())


def test_session_registers_all_tools_and_closed_loop_execution(tmp_path: Path) -> None:
    expected_tools = {
        "clock",
        "gmail_recent",
        "gmail_search",
        "gmail_read",
        "gmail_thread",
        "gmail_draft",
        "gmail_send",
        "web_search",
        "web_fetch",
        "calendar_upcoming",
        "calendar_add",
        "calendar_done",
        "weather",
    }

    async def _check_session() -> None:
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
        )
        try:
            assert expected_tools.issubset(set(session.action._tools.keys()))
        finally:
            session.close()

    asyncio.run(_check_session())

    # Closed-loop VirtualClock execution chaining calendar_add -> weather -> reply.
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    backend = _ScriptedBackend(
        [
            '<thought>先把体检记进日程。</thought><volition tool="calendar_add">2026-12-30 08:30 | 体检</volition>',
            '<thought>再查一下成都天气。</thought><volition tool="weather">成都</volition>',
            "<thought>都好了。</thought><volition>已记下体检日程，成都明天会降温记得多穿点。</volition>",
        ]
    )
    cons = ReasoningSubsystem(backend, startup_latency_ms=0)
    action = ActionSubsystem(
        tool_result_sink=lambda tn, rt, m: sensory.ingest(
            f"（工具返回 · {tn}）{rt}",
            stimulus_kind="tool",
            extra_payload={"reply_to": m.get("focus_id", "")},
        )
    )
    base_dt = datetime(2026, 12, 28, 16, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    cal_suite = CalendarToolSuite(LabConfig(), data_dir=tmp_path, now_fn=lambda: base_dt)
    weather_tool = WeatherTool(
        WeatherConfig(),
        http_get_json=lambda u: (
            {"results": [{"name": "成都", "country": "中国", "latitude": 30.57, "longitude": 104.06}]}
            if "geocoding-api" in u
            else {
                "timezone": "Asia/Shanghai",
                "current": {"temperature_2m": 14.0, "weather_code": 2},
                "daily": {
                    "time": ["2026-12-28", "2026-12-29"],
                    "weather_code": [2, 61],
                    "temperature_2m_max": [16.0, 9.0],
                    "temperature_2m_min": [8.0, 3.0],
                    "precipitation_probability_max": [20, 75],
                    "precipitation_sum": [0.0, 8.0],
                },
            }
        ),
    )
    action.register_tool("calendar_add", cal_suite.add)
    action.register_tool("weather", weather_tool.query)
    UnconsciousContainer(clock, [sensory, cons, action])

    sensory.ingest("帮我把后天早上八点半体检加到日程，再看看成都天气", stimulus_kind="dialog")
    clock.run_for(5_000)

    assert len(action.tool_calls) == 2
    assert action.tool_calls[0][1] == "calendar_add"
    assert action.tool_calls[1][1] == "weather"
    assert len(action.outputs) == 1
    assert "成都明天会降温" in action.outputs[0][1]
    assert (tmp_path / "memory" / "calendar" / "AGENDA.md").is_file()


def test_profile_dotenv_hosts_concrete_tool_and_proxy_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from msub.profiles import ProfileManager

    for pfx in ("MSUB_", "M_AGENT_"):
        for suffix in (
            "HTTP_PROXY",
            "GMAIL_PROXY",
            "WEB_PROXY",
            "CALENDAR_PROXY",
            "WEATHER_PROXY",
            "TAVILY_API_KEY",
            "WEATHER_DEFAULT_CITY",
            "MAIL_VIP_SENDERS",
            "GMAIL_ALLOW_SEND",
            "CALENDAR_BACKEND",
        ):
            monkeypatch.delenv(pfx + suffix, raising=False)

    root_env = tmp_path / ".env"
    root_env.write_text("MSUB_LLM_MODEL=base-model\n", encoding="utf-8")

    pm = ProfileManager(tmp_path / "data")
    info = pm.create_env("fresh")
    assert info.has_dotenv is False
    dotenv_path = pm.dotenv_path("fresh")
    template_text = dotenv_path.read_text(encoding="utf-8")
    for key in (
        "MSUB_HTTP_PROXY=",
        "MSUB_TAVILY_API_KEY=",
        "MSUB_WEATHER_DEFAULT_CITY=",
        "MSUB_MAIL_VIP_SENDERS=",
        "MSUB_GMAIL_ALLOW_SEND=",
        "MSUB_CALENDAR_BACKEND=",
    ):
        assert key in template_text

    dotenv_path.write_text(
        "MSUB_HTTP_PROXY=http://127.0.0.1:7890\n"
        "MSUB_TAVILY_API_KEY=tvly-prof-key\n"
        "MSUB_WEATHER_DEFAULT_CITY=成都\n"
        "MSUB_MAIL_VIP_SENDERS=boss@example.com,@school.edu\n"
        "MSUB_GMAIL_ALLOW_SEND=1\n"
        "MSUB_CALENDAR_BACKEND=gcal\n",
        encoding="utf-8",
    )
    assert pm.get_env_info("fresh").has_dotenv is True

    cfg = LabConfig.load(root_env, profile_dir=pm.env_dir("fresh"))
    assert cfg.gmail_proxy == "http://127.0.0.1:7890"
    assert cfg.web.proxy_url == "http://127.0.0.1:7890"
    assert cfg.calendar.proxy_url == "http://127.0.0.1:7890"
    assert cfg.weather.proxy_url == "http://127.0.0.1:7890"
    assert cfg.web.tavily_api_key == "tvly-prof-key"
    assert cfg.weather.default_city == "成都"
    assert cfg.mail.vip_senders == ("boss@example.com", "@school.edu")
    assert cfg.mail.allow_send is True
    assert cfg.calendar.backend == "gcal"


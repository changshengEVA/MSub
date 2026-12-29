"""Zero-dependency local JSON+AGENDA.md calendar/todo tool suite with optional Google Calendar v3."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from msub.adapters.config import LabConfig
from msub.adapters.gmail import GmailError, GmailOAuthManager, resolve_gmail_credentials

GOOGLE_CALENDAR_SCOPE = "https://www.googleapis.com/auth/calendar.events"
GCAL_API_BASE = "https://www.googleapis.com/calendar/v3"
_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_WD_CHAR_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_MAX_CAL_RESPONSE_BYTES = 4 * 1024 * 1024

_ISO_RE = re.compile(
    r"^(?P<y>\d{4})[-/](?P<m>\d{1,2})[-/](?P<d>\d{1,2})"
    r"(?:(?:T(?P<thh>\d{1,2}):(?P<tmm>\d{2})(?::(?P<tss>\d{2}))?(?P<tz>Z|[+-](?:0\d|1[0-4]):?[0-5]\d)?)"
    r"|(?:\s+(?P<hh>\d{1,2}):(?P<mm>\d{2})(?::(?P<ss>\d{2}))?))?",
    re.IGNORECASE,
)
_MD_RE = re.compile(
    r"^(?P<m>\d{1,2})[-/](?P<d>\d{1,2})"
    r"(?:\s+(?P<hh>\d{1,2}):(?P<mm>\d{2}))?"
)
_REL_RE = re.compile(
    r"^(?P<day>今天|今日|today|明天|明日|tomorrow|后天|大后天|(?:本周|这周|下周)?(?:周|星期)[一二三四五六日天])"
    r"(?:\s*(?P<ampm>上午|早上|凌晨|中午|下午|晚上|今晚)?"
    r"\s*(?P<hh>\d{1,2})(?::(?P<mm>\d{2})|点(?:(?P<half>半)|(?P<pt_min>\d{1,2})分?)?)?)?",
    re.IGNORECASE,
)
_RANGE_TAIL_RE = re.compile(r"^\s*(?:[-~～至到])\s*(?P<hh>\d{1,2})(?::(?P<mm>\d{2})|点(?P<half>半)?)")
_HEADER_KEY_MAP = {
    "title": "title",
    "标题": "title",
    "事项": "title",
    "time": "time",
    "start": "time",
    "时间": "time",
    "开始": "time",
    "end": "end",
    "结束": "end",
    "due": "due",
    "截止": "due",
    "location": "location",
    "地点": "location",
    "notes": "notes",
    "note": "notes",
    "备注": "notes",
    "kind": "kind",
    "类型": "kind",
}


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _apply_ampm(hour: int, ampm: str) -> int:
    if not ampm:
        return hour
    p = ampm.strip()
    if p in ("下午", "晚上", "今晚"):
        if 1 <= hour <= 11:
            return hour + 12
    elif p == "中午":
        if 1 <= hour <= 10:
            return hour + 12
    elif p in ("上午", "早上", "凌晨"):
        if hour == 12:
            return 0
    return hour


def _parse_tz_suffix(tz_str: str | None, default_tz: Any) -> Any:
    if not tz_str:
        return default_tz
    if tz_str.upper() == "Z":
        return timezone.utc
    clean = tz_str.replace(":", "")
    sign = 1 if clean[0] == "+" else -1
    hh = int(clean[1:3])
    mm = int(clean[3:5])
    return timezone(timedelta(minutes=sign * (hh * 60 + mm)))


def parse_datetime_expr(
    raw: str,
    base_dt: datetime,
) -> tuple[datetime | None, datetime | None, bool, str]:
    """Parse a leading datetime/range expression relative to base_dt.

    Returns (start_dt, end_dt, all_day, remaining_text).
    """
    text = str(raw or "").strip()
    if not text:
        return None, None, False, ""
    aware_base = base_dt if base_dt.tzinfo is not None else base_dt.astimezone()
    tz = aware_base.tzinfo

    start_dt: datetime | None = None
    all_day = False
    consumed = 0

    m_iso = _ISO_RE.match(text)
    if m_iso is not None:
        try:
            y, mo, d = int(m_iso.group("y")), int(m_iso.group("m")), int(m_iso.group("d"))
            if m_iso.group("thh") is not None:
                hh = int(m_iso.group("thh"))
                mm = int(m_iso.group("tmm") or "0")
                ss = int(m_iso.group("tss") or "0")
                tzi = _parse_tz_suffix(m_iso.group("tz"), tz)
                start_dt = datetime(y, mo, d, hh, mm, ss, tzinfo=tzi)
                all_day = False
            elif m_iso.group("hh") is not None:
                hh = int(m_iso.group("hh"))
                mm = int(m_iso.group("mm") or "0")
                ss = int(m_iso.group("ss") or "0")
                start_dt = datetime(y, mo, d, hh, mm, ss, tzinfo=tz)
                all_day = False
            else:
                start_dt = datetime(y, mo, d, 0, 0, 0, tzinfo=tz)
                all_day = True
            consumed = m_iso.end()
        except ValueError:
            return None, None, False, text
    else:
        m_rel = _REL_RE.match(text)
        if m_rel is not None:
            day_tok = m_rel.group("day").lower()
            target_date = aware_base.date()
            if day_tok in ("今天", "今日", "today"):
                delta = 0
            elif day_tok in ("明天", "明日", "tomorrow"):
                delta = 1
            elif day_tok == "后天":
                delta = 2
            elif day_tok == "大后天":
                delta = 3
            else:
                wd_char = day_tok[-1]
                target_wd = _WD_CHAR_MAP[wd_char]
                cur_wd = target_date.weekday()
                if day_tok.startswith("下周"):
                    delta = (7 - cur_wd) + target_wd
                elif day_tok.startswith(("本周", "这周")):
                    delta = target_wd - cur_wd
                else:
                    delta = (target_wd - cur_wd) % 7
                    if delta == 0 and m_rel.group("hh") is None:
                        delta = 7
            target_date = target_date + timedelta(days=delta)

            if m_rel.group("hh") is not None:
                ampm = m_rel.group("ampm") or ""
                if not ampm and day_tok == "今晚":
                    ampm = "今晚"
                hh = _apply_ampm(int(m_rel.group("hh")), ampm)
                if m_rel.group("mm") is not None:
                    mm = int(m_rel.group("mm"))
                elif m_rel.group("half") is not None:
                    mm = 30
                elif m_rel.group("pt_min") is not None:
                    mm = int(m_rel.group("pt_min"))
                else:
                    mm = 0
                if not (0 <= hh <= 23 and 0 <= mm <= 59):
                    return None, None, False, text
                start_dt = datetime(target_date.year, target_date.month, target_date.day, hh, mm, tzinfo=tz)
                all_day = False
            else:
                start_dt = datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=tz)
                all_day = True
            consumed = m_rel.end()
        else:
            m_md = _MD_RE.match(text)
            if m_md is not None:
                try:
                    mo, d = int(m_md.group("m")), int(m_md.group("d"))
                    y = aware_base.year
                    if m_md.group("hh") is not None:
                        hh, mm = int(m_md.group("hh")), int(m_md.group("mm") or "0")
                        start_dt = datetime(y, mo, d, hh, mm, tzinfo=tz)
                        all_day = False
                    else:
                        start_dt = datetime(y, mo, d, 0, 0, tzinfo=tz)
                        all_day = True
                    consumed = m_md.end()
                except ValueError:
                    return None, None, False, text

    if start_dt is None:
        return None, None, False, text

    end_dt: datetime | None = None
    rest = text[consumed:]
    if not all_day:
        m_rng = _RANGE_TAIL_RE.match(rest)
        if m_rng is not None:
            eh = int(m_rng.group("hh"))
            em = 30 if m_rng.group("half") else int(m_rng.group("mm") or "0")
            if 0 <= eh <= 23 and 0 <= em <= 59:
                cand_end = start_dt.replace(hour=eh, minute=em, second=0, microsecond=0)
                if cand_end <= start_dt:
                    cand_end += timedelta(days=1)
                end_dt = cand_end
                rest = rest[m_rng.end() :]

    return start_dt, end_dt, all_day, rest.strip(" \t,，;；|:-")


@dataclass
class CalendarItem:
    """Single persisted calendar event or todo entry."""

    item_id: str
    kind: str  # "event" | "todo"
    title: str
    start_iso: str | None = None
    end_iso: str | None = None
    due_iso: str | None = None
    all_day: bool = False
    location: str = ""
    notes: str = ""
    status: str = "pending"  # "pending" | "done" | "cancelled"
    gcal_id: str | None = None
    created_iso: str = ""


def _parse_iso(val: str | None, default_tz: Any) -> datetime | None:
    if not val:
        return None
    clean = val.strip()
    if clean.endswith("Z"):
        clean = clean[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(clean)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=default_tz)
    except ValueError:
        return None


def _fmt_time_span(item: CalendarItem, default_tz: Any) -> str:
    if item.kind == "todo":
        if item.due_iso:
            due = _parse_iso(item.due_iso, default_tz)
            if due is not None:
                return f"截止 {due.strftime('%Y-%m-%d %H:%M')}" if not item.all_day else f"截止 {due.strftime('%Y-%m-%d')}"
        return "待办"
    st = _parse_iso(item.start_iso, default_tz)
    if st is None:
        return "未定时间"
    wd = _WEEKDAYS_ZH[st.weekday()]
    if item.all_day:
        return f"{st.strftime('%Y-%m-%d')}（{wd}，全天）"
    en = _parse_iso(item.end_iso, default_tz)
    if en is not None and en.date() == st.date():
        return f"{st.strftime('%Y-%m-%d')}（{wd}）{st.strftime('%H:%M')}–{en.strftime('%H:%M')}"
    if en is not None:
        return f"{st.strftime('%Y-%m-%d %H:%M')} – {en.strftime('%Y-%m-%d %H:%M')}"
    return f"{st.strftime('%Y-%m-%d')}（{wd}）{st.strftime('%H:%M')}"


def _proximity_tag(item: CalendarItem, base_dt: datetime) -> str:
    if item.status != "pending":
        return "[已完成]" if item.status == "done" else "[已取消]"
    tz = base_dt.tzinfo
    target = _parse_iso(item.due_iso if item.kind == "todo" else item.start_iso, tz)
    if target is None:
        return ""
    if item.all_day:
        diff_days = (target.date() - base_dt.date()).days
        if diff_days == 0:
            return "[今天]"
        if diff_days == 1:
            return "[明天]"
        if diff_days > 1:
            return f"[{diff_days} 天后]"
        return f"[已逾期 {-diff_days} 天]"

    end_dt = _parse_iso(item.end_iso, tz) if item.kind == "event" else None
    if end_dt is not None and target <= base_dt <= end_dt:
        return "[进行中]"
    delta_min = round((target - base_dt).total_seconds() / 60)
    if -60 <= delta_min <= 0 and item.kind == "event" and end_dt is None:
        return "[进行中]"
    if delta_min < 0:
        over = -delta_min
        if over < 60:
            return f"[已逾期 {over} 分钟]"
        if over < 1440:
            return f"[已逾期 {over // 60} 小时]"
        return f"[已逾期 {over // 1440} 天]"
    if delta_min < 60:
        return f"[还有 {delta_min} 分钟]"
    if delta_min < 24 * 60:
        return f"[还有 {round(delta_min / 60)} 小时]"
    if target.date() == (base_dt + timedelta(days=1)).date():
        return f"[明天 {target.strftime('%H:%M')}]"
    days_ahead = (target.date() - base_dt.date()).days
    return f"[{days_ahead} 天后]"


def parse_calendar_add_arg(raw: str, base_dt: datetime) -> dict[str, Any]:
    """Parse JSON, key:value lines, pipe shorthand, or natural single-line input."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("请提供日程或待办内容（例如：\"明天 15:00 | 项目评审 | A座\" 或 \"todo | 提交周报\"）")

    aware_base = base_dt if base_dt.tzinfo is not None else base_dt.astimezone()

    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                kind = str(obj.get("kind") or "").strip().lower()
                title = str(obj.get("title") or obj.get("summary") or "").strip()
                time_raw = str(obj.get("start") or obj.get("time") or "").strip()
                end_raw = str(obj.get("end") or "").strip()
                due_raw = str(obj.get("due") or "").strip()
                location = str(obj.get("location") or "").strip()
                notes = str(obj.get("notes") or obj.get("description") or "").strip()
                start_dt, end_dt, all_day, _ = parse_datetime_expr(time_raw, aware_base) if time_raw else (None, None, False, "")
                if end_raw and end_dt is None:
                    e_dt, _, _, _ = parse_datetime_expr(end_raw, start_dt or aware_base)
                    end_dt = e_dt
                due_dt, _, due_all_day, _ = parse_datetime_expr(due_raw, aware_base) if due_raw else (None, None, False, "")
                if not kind:
                    kind = "event" if start_dt is not None else "todo"
                if kind == "todo" and due_dt is None and start_dt is not None:
                    due_dt, due_all_day = start_dt, all_day
                    start_dt = None
                if not title:
                    raise ValueError("缺少标题 title")
                return {
                    "kind": "event" if kind == "event" else "todo",
                    "title": title,
                    "start_dt": start_dt,
                    "end_dt": end_dt,
                    "due_dt": due_dt,
                    "all_day": due_all_day if kind == "todo" else all_day,
                    "location": location,
                    "notes": notes,
                }
        except json.JSONDecodeError:
            pass

    if "\n" in text:
        fields: dict[str, str] = {}
        extra_lines: list[str] = []
        for ln in text.replace("\r\n", "\n").split("\n"):
            clean_ln = ln.strip()
            if not clean_ln:
                continue
            m = re.match(r"^([A-Za-z_\-\u4e00-\u9fff]+)\s*[:：]\s*(.*)$", clean_ln)
            if m is not None:
                canon = _HEADER_KEY_MAP.get(m.group(1).strip().lower())
                if canon is not None:
                    fields[canon] = m.group(2).strip()
                    continue
            extra_lines.append(clean_ln)
        if fields:
            title = fields.get("title") or (extra_lines[0] if extra_lines else "")
            if not title:
                raise ValueError("缺少日程标题")
            time_raw = fields.get("time", "")
            end_raw = fields.get("end", "")
            due_raw = fields.get("due", "")
            raw_kind = fields.get("kind", "").lower()
            start_dt, end_dt, all_day, _ = parse_datetime_expr(time_raw, aware_base) if time_raw else (None, None, False, "")
            if end_raw and end_dt is None:
                e_dt, _, _, _ = parse_datetime_expr(end_raw, start_dt or aware_base)
                end_dt = e_dt
            due_dt, _, due_all_day, _ = parse_datetime_expr(due_raw, aware_base) if due_raw else (None, None, False, "")
            kind = "todo" if raw_kind in ("todo", "task", "待办") or (not start_dt and not raw_kind) else "event"
            notes = fields.get("notes", "")
            if not notes and len(extra_lines) > (1 if not fields.get("title") else 0):
                notes = "\n".join(extra_lines[1:] if not fields.get("title") else extra_lines)
            return {
                "kind": kind,
                "title": title,
                "start_dt": start_dt if kind == "event" else None,
                "end_dt": end_dt if kind == "event" else None,
                "due_dt": due_dt,
                "all_day": due_all_day if kind == "todo" else all_day,
                "location": fields.get("location", ""),
                "notes": notes,
            }

    if "|" in text:
        parts = [p.strip() for p in text.split("|")]
        first = parts[0]
        first_low = first.lower()
        if first_low in ("todo", "task", "待办"):
            title = parts[1] if len(parts) >= 2 else ""
            if not title:
                raise ValueError("待办标题不能为空")
            due_dt: datetime | None = None
            all_day = False
            notes = parts[2] if len(parts) >= 3 else ""
            if len(parts) >= 3:
                d_dt, _, d_all, d_rest = parse_datetime_expr(parts[2], aware_base)
                if d_dt is not None and not d_rest:
                    due_dt, all_day = d_dt, d_all
                    notes = parts[3] if len(parts) >= 4 else ""
            return {
                "kind": "todo",
                "title": title,
                "start_dt": None,
                "end_dt": None,
                "due_dt": due_dt,
                "all_day": all_day,
                "location": "",
                "notes": notes,
            }
        start_dt, end_dt, all_day, rest = parse_datetime_expr(first, aware_base)
        if start_dt is not None and len(parts) >= 2:
            title = parts[1] if parts[1] else rest
            if not title:
                raise ValueError("日程标题不能为空")
            return {
                "kind": "event",
                "title": title,
                "start_dt": start_dt,
                "end_dt": end_dt,
                "due_dt": None,
                "all_day": all_day,
                "location": parts[2] if len(parts) >= 3 else "",
                "notes": parts[3] if len(parts) >= 4 else "",
            }

    # Natural single-line: "todo: xxx" or "<leading time> <title>" or plain todo
    m_todo = re.match(r"^(?:todo|task|待办)\s*[:：]?\s*(.+)$", text, re.IGNORECASE)
    if m_todo is not None:
        return {
            "kind": "todo",
            "title": m_todo.group(1).strip(),
            "start_dt": None,
            "end_dt": None,
            "due_dt": None,
            "all_day": False,
            "location": "",
            "notes": "",
        }

    start_dt, end_dt, all_day, rest = parse_datetime_expr(text, aware_base)
    if start_dt is not None and rest:
        return {
            "kind": "event",
            "title": rest,
            "start_dt": start_dt,
            "end_dt": end_dt,
            "due_dt": None,
            "all_day": all_day,
            "location": "",
            "notes": "",
        }

    return {
        "kind": "todo",
        "title": text,
        "start_dt": None,
        "end_dt": None,
        "due_dt": None,
        "all_day": False,
        "location": "",
        "notes": "",
    }


def _gcal_request_sync(
    method: str,
    url: str,
    access_token: str,
    payload: dict[str, Any] | None = None,
    *,
    proxy_url: str | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "www.googleapis.com":
        raise ValueError("Google Calendar API requests must target https://www.googleapis.com")
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = Request(url, data=data, headers=headers, method=method.upper())
    opener = (
        build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
        if proxy_url
        else build_opener()
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(_MAX_CAL_RESPONSE_BYTES + 1)
        if not raw:
            return {}
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else {}
    except HTTPError as exc:
        exc.close()
        raise GmailError(f"Google Calendar API HTTP {exc.code}", status_code=exc.code) from None
    except (URLError, TimeoutError, OSError):
        raise GmailError("Google Calendar API request failed or timed out") from None
    except ValueError:
        raise GmailError("Google Calendar API returned invalid JSON") from None


class CalendarToolSuite:
    """Profile-scoped calendar and todo manager (local JSON + AGENDA.md, optional Google Calendar)."""

    def __init__(
        self,
        config: LabConfig,
        data_dir: str | Path = "data",
        *,
        shared_gmail_dir: str | Path | None = None,
        now_fn: Callable[[], datetime] | None = None,
        sleep: Callable[[int], Awaitable[None]] | None = None,
        gcal_http_fn: Callable[[str, str, str, dict[str, Any] | None], dict[str, Any]] | None = None,
    ) -> None:
        self._config = config
        self._data_dir = Path(data_dir)
        self._shared_gmail_dir = Path(shared_gmail_dir) if shared_gmail_dir is not None else None
        self._cal_dir = self._data_dir / "memory" / "calendar"
        self._events_path = self._cal_dir / "events.json"
        self._agenda_path = self._cal_dir / "AGENDA.md"
        self._now_fn: Callable[[], datetime] = (
            now_fn if now_fn is not None else (lambda: datetime.now().astimezone())
        )
        self._sleep = sleep
        self._gcal_http_fn = gcal_http_fn
        self._oauth: GmailOAuthManager | None = None
        self._seq: int = 0
        self._items: list[CalendarItem] = []
        self._load()

    def _base_dt(self) -> datetime:
        dt = self._now_fn()
        return dt if dt.tzinfo is not None else dt.astimezone()

    def _load(self) -> None:
        if not self._events_path.is_file():
            return
        try:
            raw = json.loads(self._events_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        try:
            self._seq = int(raw.get("seq") or 0)
        except (TypeError, ValueError):
            self._seq = 0
        loaded: list[CalendarItem] = []
        for entry in raw.get("items") or []:
            if not isinstance(entry, dict) or not entry.get("item_id"):
                continue
            loaded.append(
                CalendarItem(
                    item_id=str(entry["item_id"]),
                    kind=str(entry.get("kind") or "todo"),
                    title=str(entry.get("title") or ""),
                    start_iso=entry.get("start_iso"),
                    end_iso=entry.get("end_iso"),
                    due_iso=entry.get("due_iso"),
                    all_day=bool(entry.get("all_day", False)),
                    location=str(entry.get("location") or ""),
                    notes=str(entry.get("notes") or ""),
                    status=str(entry.get("status") or "pending"),
                    gcal_id=entry.get("gcal_id"),
                    created_iso=str(entry.get("created_iso") or ""),
                )
            )
        self._items = loaded

    def _save(self) -> None:
        payload = {"seq": self._seq, "items": [asdict(it) for it in self._items]}
        _write_text_atomic(self._events_path, json.dumps(payload, ensure_ascii=False, indent=2))
        self._render_agenda_md()

    def _render_agenda_md(self) -> None:
        tz = self._base_dt().tzinfo
        events = [it for it in self._items if it.kind == "event" and it.status == "pending"]
        events.sort(key=lambda x: x.start_iso or "9999")
        todos = [it for it in self._items if it.kind == "todo" and it.status == "pending"]
        todos.sort(key=lambda x: (x.due_iso or "9999", x.item_id))
        closed = [it for it in self._items if it.status != "pending"]

        lines = ["# 日程与待办（AGENDA）", "", "## 日程安排"]
        if events:
            for it in events:
                loc = f" @ {it.location}" if it.location else ""
                note = f" — {it.notes}" if it.notes else ""
                lines.append(f"- [ ] `[{it.item_id}]` {_fmt_time_span(it, tz)} | **{it.title}**{loc}{note}")
        else:
            lines.append("- （暂无待进行日程）")

        lines.extend(["", "## 待办事项 (Todos)"])
        if todos:
            for it in todos:
                due = f"（{_fmt_time_span(it, tz)}）" if it.due_iso else ""
                note = f" — {it.notes}" if it.notes else ""
                lines.append(f"- [ ] `[{it.item_id}]` **{it.title}**{due}{note}")
        else:
            lines.append("- （暂无未完成待办）")

        if closed:
            lines.extend(["", "## 已完成/已取消"])
            for it in closed[-30:]:
                mark = "x" if it.status == "done" else "-"
                label = "已完成" if it.status == "done" else "已取消"
                lines.append(f"- [{mark}] `[{it.item_id}]` ({label}) {it.title}")

        _write_text_atomic(self._agenda_path, "\n".join(lines) + "\n")

    def _get_oauth(self) -> GmailOAuthManager:
        if self._oauth is not None:
            return self._oauth
        gmail_cfg, token_path = resolve_gmail_credentials(
            self._config,
            self._data_dir,
            shared_gmail_dir=self._shared_gmail_dir,
        )
        if gmail_cfg is None:
            raise GmailError(
                "启用 Google Calendar 需要配置 OAuth 凭证（与 Gmail 共用 client_secret.json）。"
            )
        self._oauth = GmailOAuthManager(gmail_cfg, token_path)
        return self._oauth

    async def _gcal_call(
        self,
        method: str,
        path: str,
        *,
        params: list[tuple[str, str]] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cal_id = quote(self._config.calendar.gcal_calendar_id or "primary", safe="")
        url = f"{GCAL_API_BASE}/calendars/{cal_id}/{path.lstrip('/')}"
        if params:
            url += "?" + urlencode(params)
        oauth = self._get_oauth()
        token = await oauth.get_access_token(required_scope=GOOGLE_CALENDAR_SCOPE)
        try:
            if self._gcal_http_fn is not None:
                return await asyncio.to_thread(self._gcal_http_fn, method, url, token, payload)
            return await asyncio.to_thread(
                _gcal_request_sync,
                method,
                url,
                token,
                payload,
                proxy_url=self._config.calendar.proxy_url,
            )
        except GmailError as exc:
            if exc.status_code == 403:
                token = await oauth.get_access_token(
                    required_scope=GOOGLE_CALENDAR_SCOPE,
                    force_reauth=True,
                )
                if self._gcal_http_fn is not None:
                    return await asyncio.to_thread(self._gcal_http_fn, method, url, token, payload)
                return await asyncio.to_thread(
                    _gcal_request_sync,
                    method,
                    url,
                    token,
                    payload,
                    proxy_url=self._config.calendar.proxy_url,
                )
            raise

    def _find_conflicts(self, start_dt: datetime, end_dt: datetime | None, all_day: bool) -> list[CalendarItem]:
        if all_day:
            return []
        tz = start_dt.tzinfo
        cand_end = end_dt if end_dt is not None else (start_dt + timedelta(minutes=60))
        conflicts: list[CalendarItem] = []
        for it in self._items:
            if it.kind != "event" or it.status != "pending" or it.all_day:
                continue
            ex_st = _parse_iso(it.start_iso, tz)
            if ex_st is None:
                continue
            ex_en = _parse_iso(it.end_iso, tz) or (ex_st + timedelta(minutes=60))
            if start_dt < ex_en and cand_end > ex_st:
                conflicts.append(it)
        return conflicts

    async def add(self, arg: str, _meta: dict[str, Any] | None = None) -> str:
        base_dt = self._base_dt()
        parsed = parse_calendar_add_arg(arg, base_dt)
        kind: str = parsed["kind"]
        title: str = parsed["title"]
        start_dt: datetime | None = parsed["start_dt"]
        end_dt: datetime | None = parsed["end_dt"]
        due_dt: datetime | None = parsed["due_dt"]
        all_day: bool = parsed["all_day"]
        location: str = parsed["location"]
        notes: str = parsed["notes"]

        conflicts = self._find_conflicts(start_dt, end_dt, all_day) if (kind == "event" and start_dt is not None) else []

        gcal_id: str | None = None
        if self._config.calendar.backend == "gcal" and kind == "event" and start_dt is not None:
            gcal_body: dict[str, Any] = {"summary": title}
            if location:
                gcal_body["location"] = location
            if notes:
                gcal_body["description"] = notes
            if all_day:
                gcal_body["start"] = {"date": start_dt.strftime("%Y-%m-%d")}
                gcal_body["end"] = {"date": (start_dt + timedelta(days=1)).strftime("%Y-%m-%d")}
            else:
                eff_end = end_dt if end_dt is not None else (start_dt + timedelta(minutes=60))
                gcal_body["start"] = {"dateTime": start_dt.isoformat()}
                gcal_body["end"] = {"dateTime": eff_end.isoformat()}
            resp = await self._gcal_call("POST", "events", payload=gcal_body)
            gcal_id = str(resp.get("id") or "").strip() or None

        self._seq += 1
        item = CalendarItem(
            item_id=f"cal:{self._seq}",
            kind=kind,
            title=title,
            start_iso=start_dt.isoformat() if start_dt is not None else None,
            end_iso=end_dt.isoformat() if end_dt is not None else None,
            due_iso=due_dt.isoformat() if due_dt is not None else None,
            all_day=all_day,
            location=location,
            notes=notes,
            status="pending",
            gcal_id=gcal_id,
            created_iso=base_dt.isoformat(timespec="seconds"),
        )
        self._items.append(item)
        self._save()

        tz = base_dt.tzinfo
        kind_label = "日程" if kind == "event" else "待办"
        loc_str = f" | 地点：{location}" if location else ""
        gcal_str = f" [gcal={gcal_id}]" if gcal_id else ""
        out = f"已新增{kind_label} [id={item.item_id}]{gcal_str}：{_fmt_time_span(item, tz)} | {title}{loc_str}"
        if conflicts:
            names = "；".join(f"[{c.item_id}] {c.title}（{_fmt_time_span(c, tz)}）" for c in conflicts[:3])
            out += f"\n⚠️ 时间冲突提醒：与 {names} 重叠"
        return out

    async def upcoming(self, arg: str = "", _meta: dict[str, Any] | None = None) -> str:
        base_dt = self._base_dt()
        tz = base_dt.tzinfo
        raw = str(arg or "").strip()
        low = raw.lower()

        show_events = True
        show_todos = True
        show_closed = False
        keyword = ""
        window_days = self._config.calendar.default_days
        win_start = base_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        win_end: datetime | None = win_start + timedelta(days=window_days, hours=23, minutes=59, seconds=59)

        if low in ("", "week", "7d", "upcoming"):
            pass
        elif low in ("today", "今天", "今日"):
            win_end = win_start.replace(hour=23, minute=59, second=59)
            window_days = 1
        elif low in ("tomorrow", "明天", "明日"):
            win_start = win_start + timedelta(days=1)
            win_end = win_start.replace(hour=23, minute=59, second=59)
            window_days = 1
        elif low in ("todo", "todos", "待办", "task", "tasks"):
            show_events = False
        elif low in ("all", "全部"):
            win_start = datetime(2000, 1, 1, tzinfo=tz)
            win_end = None
            show_closed = True
        else:
            m_days = re.fullmatch(r"(\d{1,3})\s*(?:d|day|days|天)?", low)
            if m_days is not None:
                window_days = max(1, min(90, int(m_days.group(1))))
                win_end = win_start + timedelta(days=window_days)
            else:
                keyword = raw.lower()
                win_start = datetime(2000, 1, 1, tzinfo=tz)
                win_end = None

        matched_events: list[CalendarItem] = []
        if show_events:
            for it in self._items:
                if it.kind != "event":
                    continue
                if not show_closed and it.status != "pending":
                    continue
                if keyword and keyword not in f"{it.title} {it.location} {it.notes}".lower():
                    continue
                st = _parse_iso(it.start_iso, tz)
                if st is not None:
                    en = _parse_iso(it.end_iso, tz) or st
                    if win_end is not None and (st > win_end or en < win_start):
                        continue
                matched_events.append(it)

            if self._config.calendar.backend == "gcal" and win_end is not None:
                try:
                    data = await self._gcal_call(
                        "GET",
                        "events",
                        params=[
                            ("singleEvents", "true"),
                            ("orderBy", "startTime"),
                            ("timeMin", win_start.isoformat()),
                            ("timeMax", win_end.isoformat()),
                            ("maxResults", "20"),
                        ],
                    )
                    known_gids = {it.gcal_id for it in matched_events if it.gcal_id}
                    for ev in data.get("items") or []:
                        if not isinstance(ev, dict):
                            continue
                        gid = str(ev.get("id") or "").strip()
                        if gid and gid in known_gids:
                            continue
                        st_obj = ev.get("start") if isinstance(ev.get("start"), dict) else {}
                        en_obj = ev.get("end") if isinstance(ev.get("end"), dict) else {}
                        all_d = bool(st_obj.get("date") and not st_obj.get("dateTime"))
                        s_iso = str(st_obj.get("dateTime") or st_obj.get("date") or "").strip() or None
                        e_iso = str(en_obj.get("dateTime") or en_obj.get("date") or "").strip() or None
                        title = str(ev.get("summary") or "(无标题)").strip()
                        loc = str(ev.get("location") or "").strip()
                        if keyword and keyword not in f"{title} {loc}".lower():
                            continue
                        matched_events.append(
                            CalendarItem(
                                item_id=f"gcal:{gid[:8]}" if gid else "gcal",
                                kind="event",
                                title=title,
                                start_iso=s_iso,
                                end_iso=e_iso,
                                all_day=all_d,
                                location=loc,
                                status="pending",
                                gcal_id=gid or None,
                            )
                        )
                except GmailError as exc:
                    if not matched_events:
                        return f"读取 Google Calendar 失败：{exc}"

            matched_events.sort(key=lambda x: x.start_iso or "9999")

        matched_todos: list[CalendarItem] = []
        if show_todos:
            for it in self._items:
                if it.kind != "todo":
                    continue
                if not show_closed and it.status != "pending":
                    continue
                if keyword and keyword not in f"{it.title} {it.notes}".lower():
                    continue
                matched_todos.append(it)
            matched_todos.sort(key=lambda x: (x.due_iso or "9999", x.item_id))

        if not matched_events and not matched_todos:
            return "当前查询范围内没有日程或待办事项。"

        lines: list[str] = []
        if matched_events:
            lines.append(f"日程安排（{len(matched_events)} 项）：")
            for it in matched_events:
                prox = _proximity_tag(it, base_dt)
                loc = f" | 地点：{it.location}" if it.location else ""
                lines.append(f"- [{it.item_id}] {_fmt_time_span(it, tz)} {prox} | {it.title}{loc}")
        if matched_todos:
            if lines:
                lines.append("")
            lines.append(f"待办事项（{len(matched_todos)} 项）：")
            for it in matched_todos:
                prox = _proximity_tag(it, base_dt)
                due_part = f"（{_fmt_time_span(it, tz)}）" if it.due_iso else ""
                prox_part = f" {prox}" if prox else ""
                lines.append(f"- [{it.item_id}] {it.title}{due_part}{prox_part}")
        return "\n".join(lines)

    async def done(self, arg: str, _meta: dict[str, Any] | None = None) -> str:
        raw = str(arg or "").strip()
        if not raw:
            return "请提供要结项的日程/待办编号（如 cal:1）或关键词。"

        target_status = "done"
        query = raw
        m_cancel = re.match(r"^(?:cancel|取消|删除)\s*[:：]?\s*(.+)$", raw, re.IGNORECASE)
        if m_cancel is not None:
            target_status = "cancelled"
            query = m_cancel.group(1).strip()

        clean_q = query.strip().lower()
        if clean_q.startswith("id="):
            clean_q = clean_q[3:].strip()

        match: CalendarItem | None = None
        for it in self._items:
            if it.item_id.lower() == clean_q:
                match = it
                break
        if match is None:
            for it in self._items:
                if it.status == "pending" and clean_q in it.title.lower():
                    match = it
                    break
        if match is None:
            return f"未找到与『{query}』匹配的日程或待办。"

        if self._config.calendar.backend == "gcal" and match.gcal_id:
            if target_status == "cancelled":
                await self._gcal_call("DELETE", f"events/{quote(match.gcal_id, safe='')}")
            else:
                await self._gcal_call(
                    "PATCH",
                    f"events/{quote(match.gcal_id, safe='')}",
                    payload={"summary": f"[已完成] {match.title}"},
                )

        match.status = target_status
        self._save()
        label = "已完成" if target_status == "done" else "已取消"
        return f"已将 [{match.item_id}] {match.title} 标记为{label}。"

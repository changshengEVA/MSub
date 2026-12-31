"""Thread-safe trace projection and JS API bridge for the standalone desktop chat window."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime
import inspect
import json
from pathlib import Path
import re
from typing import Any, TypeVar
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
import webbrowser

from msub.core.trace import TraceRecord
from msub.diagnostics import save_clip_bundle
from msub.lab.session import LabSession
from msub.profiles import ProfileInUseError, ProfileManager, validate_env_name
from msub.shells.base import GatewayShellClient

T = TypeVar("T")

DEFAULT_CHAT_CHANNEL = "chat_desktop"
DEFAULT_CHAT_CHANNEL_DESC = "本地桌面聊天窗（主人当前电脑）"

_LEADING_THOUGHT_RE = re.compile(r"^（默念）\s*")
_LEADING_ECHO_RE = re.compile(r"^（(?:记忆回声|实体认知)(?:[^）]{0,40})）\s*")


def project_trace_for_chat(
    rec: TraceRecord,
    *,
    local_channel: str | None = None,
) -> dict[str, Any] | None:
    """Project a single TraceRecord into a minimal desktop chat item or None."""
    ev_type = rec.event_type
    data = rec.data if isinstance(rec.data, dict) else {}
    loc = str(local_channel).strip().lower() if local_channel is not None else None

    if ev_type == "SIGNAL_EMITTED":
        kind = str(data.get("kind", ""))
        payload = data.get("payload") if isinstance(data.get("payload"), dict) else {}
        text = str(payload.get("text", "")).strip()
        if not text:
            return None

        if kind == "sensory_onset":
            stim_kind = str(payload.get("stimulus_kind") or payload.get("channel") or "")
            origin = str(payload.get("origin") or "").strip().lower()
            sender = str(payload.get("sender_name") or "").strip()
            if stim_kind == "dialog":
                if loc and origin and origin != loc:
                    body = f"{sender}: {text}" if sender else text
                    return {
                        "seq": rec.seq,
                        "t": rec.timestamp_ms,
                        "role": "inner",
                        "tag": f"外部·{origin}",
                        "text": body,
                    }
                return {"seq": rec.seq, "t": rec.timestamp_ms, "role": "user", "text": text}
            if stim_kind == "tool":
                return {"seq": rec.seq, "t": rec.timestamp_ms, "role": "inner", "tag": "返回", "text": text}
            if stim_kind == "system":
                return {"seq": rec.seq, "t": rec.timestamp_ms, "role": "inner", "tag": "系统", "text": text}
            if stim_kind == "env" and loc and origin and origin != loc:
                body = f"{sender}: {text}" if sender else text
                return {
                    "seq": rec.seq,
                    "t": rec.timestamp_ms,
                    "role": "inner",
                    "tag": f"环境·{origin}",
                    "text": body,
                }
            tag = "环境" if stim_kind == "env" else "事件"
            return {"seq": rec.seq, "t": rec.timestamp_ms, "role": "inner", "tag": tag, "text": text}

        if kind == "thought":
            clean = _LEADING_THOUGHT_RE.sub("", text).strip()
            if not clean:
                return None
            return {"seq": rec.seq, "t": rec.timestamp_ms, "role": "inner", "tag": "默念", "text": clean}

        if kind == "memory_echo":
            clean = _LEADING_ECHO_RE.sub("", text).strip()
            if not clean:
                return None
            return {"seq": rec.seq, "t": rec.timestamp_ms, "role": "inner", "tag": "回声", "text": clean}

        return None

    if ev_type == "ACTION_OUTPUT":
        text = str(data.get("text", "")).strip()
        tool_name = str(data.get("tool") or "").strip()
        if tool_name:
            return {
                "seq": rec.seq,
                "t": rec.timestamp_ms,
                "role": "inner",
                "tag": f"工具·{tool_name}",
                "text": text,
            }
        if not text:
            return None
        out_ch = str(data.get("channel") or "").strip().lower()
        if loc and out_ch and out_ch != loc:
            return {
                "seq": rec.seq,
                "t": rec.timestamp_ms,
                "role": "inner",
                "tag": f"发往·{out_ch}",
                "text": text,
            }
        return {"seq": rec.seq, "t": rec.timestamp_ms, "role": "agent", "text": text}

    if ev_type == "STREAM_INTERRUPTED":
        prefix_len = int(data.get("prefix_len", 0))
        return {
            "seq": rec.seq,
            "t": rec.timestamp_ms,
            "role": "inner",
            "tag": "打断",
            "text": f"保留 {prefix_len} 字续写",
        }

    if ev_type == "SUBSYSTEM_ERROR":
        source = str(data.get("source", "?"))
        error = str(data.get("error", ""))
        return {
            "seq": rec.seq,
            "t": rec.timestamp_ms,
            "role": "error",
            "text": f"{source}: {error}",
        }

    return None


def _backend_meta_from_snap(snap: dict[str, Any]) -> tuple[str, bool]:
    label = str(snap.get("backend_label", ""))
    cfg_pub = snap.get("config") if isinstance(snap.get("config"), dict) else {}
    llm_info = cfg_pub.get("llm") if isinstance(cfg_pub.get("llm"), dict) else None
    is_llm = label.startswith("LLM") and llm_info is not None and bool(llm_info.get("model"))
    if is_llm:
        return str(llm_info["model"]), True
    return "template", False


class _RemoteBrainMirror:
    """SSE trace/state mirror and lightweight HTTP RPC helper for an attached remote LabServer."""

    def __init__(self, lab_url: str) -> None:
        self.lab_url = str(lab_url).rstrip("/")
        parsed = urlsplit(self.lab_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        self.state: dict[str, Any] = {}
        self.now_ms: int = 0
        self.records: list[TraceRecord] = []
        self._seen_seqs: set[int] = set()
        self.profiles_enabled: bool = False
        self.ready_event = asyncio.Event()
        self._stop = asyncio.Event()
        self._writer: asyncio.StreamWriter | None = None
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run_sse_loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def _apply_event(self, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type") or "")
        if mtype == "hello":
            st = msg.get("state")
            if isinstance(st, dict):
                self.state = dict(st)
                self.now_ms = int(st.get("now_ms", self.now_ms))
            self.ready_event.set()
        elif mtype == "session_reset":
            st = msg.get("state")
            if isinstance(st, dict):
                self.state = dict(st)
                self.now_ms = int(st.get("now_ms", self.now_ms))
            self.records.clear()
            self._seen_seqs.clear()
        elif mtype == "clock":
            if isinstance(msg.get("now_ms"), (int, float)):
                self.now_ms = int(msg["now_ms"])
        elif mtype == "trace":
            rec_raw = msg.get("record")
            if isinstance(rec_raw, dict):
                seq = int(rec_raw.get("seq", 0))
                if seq and seq in self._seen_seqs:
                    return
                if seq:
                    self._seen_seqs.add(seq)
                self.records.append(
                    TraceRecord(
                        seq=seq,
                        event_type=str(rec_raw.get("event_type") or ""),
                        timestamp_ms=int(rec_raw.get("timestamp_ms", 0)),
                        data=dict(rec_raw.get("data")) if isinstance(rec_raw.get("data"), dict) else {},
                    )
                )
                if len(self.records) > 2000:
                    drop = self.records[:-2000]
                    self.records = self.records[-2000:]
                    for d in drop:
                        self._seen_seqs.discard(d.seq)

    async def _run_sse_loop(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            reader: asyncio.StreamReader | None = None
            writer: asyncio.StreamWriter | None = None
            try:
                reader, writer = await asyncio.open_connection(self._host, self._port)
                self._writer = writer
                req = (
                    f"GET /api/events HTTP/1.1\r\n"
                    f"Host: {self._host}:{self._port}\r\n"
                    f"Accept: text/event-stream\r\n"
                    f"Connection: keep-alive\r\n"
                    f"\r\n"
                ).encode("ascii")
                writer.write(req)
                await writer.drain()

                status_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if b"200" not in status_line:
                    raise ConnectionError(f"SSE rejected: {status_line.decode('latin-1', 'ignore').strip()}")
                while True:
                    hdr = await asyncio.wait_for(reader.readline(), timeout=5.0)
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break

                backoff = 0.5
                while not self._stop.is_set():
                    line = await reader.readline()
                    if not line:
                        break
                    if not line.startswith(b"data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw.decode("utf-8"))
                    except ValueError:
                        continue
                    if isinstance(msg, dict):
                        self._apply_event(msg)
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            finally:
                self._writer = None
                if writer is not None:
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:
                        pass
            if self._stop.is_set():
                break
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2.0, 5.0)

    def _sync_http_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        url = f"{self.lab_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method.upper())
        opener = build_opener(ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def http_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._sync_http_json, method, path, payload, timeout)


class DesktopChatBridge:
    """Thread-safe JS API bridge supporting both hosted brain and attached thin-shell modes."""

    def __init__(
        self,
        session: LabSession | None,
        loop: asyncio.AbstractEventLoop,
        *,
        lab_url: str | None = None,
        profile_manager: ProfileManager | None = None,
        shell_client: GatewayShellClient | None = None,
        remote: _RemoteBrainMirror | None = None,
        local_channel: str = DEFAULT_CHAT_CHANNEL,
    ) -> None:
        self._session = session
        self._loop = loop
        self._lab_url = lab_url
        self._profile_manager = profile_manager
        self._shell_client = shell_client
        self._remote = remote
        self._local_channel = str(local_channel or DEFAULT_CHAT_CHANNEL).strip().lower() or DEFAULT_CHAT_CHANNEL
        self._overlay: Any = None

    def set_overlay(self, overlay: Any) -> None:
        self._overlay = overlay

    def get_overlay_state(self) -> dict[str, Any]:
        if self._overlay is None:
            return {
                "supported": False,
                "attached": False,
                "opacity": 0.82,
                "always_on_top": True,
                "passthrough": False,
                "collapsed": False,
            }
        return self._overlay.state()

    def set_opacity(self, opacity: float) -> dict[str, Any]:
        if self._overlay is None:
            return self.get_overlay_state()
        return self._overlay.set_opacity(opacity)

    def set_always_on_top(self, enabled: bool) -> dict[str, Any]:
        if self._overlay is None:
            return self.get_overlay_state()
        return self._overlay.set_always_on_top(bool(enabled))

    def set_passthrough(self, enabled: bool) -> dict[str, Any]:
        if self._overlay is None:
            return self.get_overlay_state()
        return self._overlay.set_passthrough(bool(enabled))

    def set_collapsed(self, collapsed: bool, collapsed_height: int = 92) -> dict[str, Any]:
        if self._overlay is None:
            return self.get_overlay_state()
        return self._overlay.set_collapsed(bool(collapsed), int(collapsed_height))

    def set_interactive_zones(self, zones: list[list[float]]) -> dict[str, Any]:
        if self._overlay is None:
            return {"ok": False, "count": 0}
        return self._overlay.set_interactive_zones(zones)

    def start_drag(self) -> dict[str, Any]:
        if self._overlay is None:
            return {"ok": False}
        return self._overlay.start_drag()

    def start_resize(self, edge: str) -> dict[str, Any]:
        if self._overlay is None:
            return {"ok": False}
        return self._overlay.start_resize(edge)

    def minimize_window(self) -> dict[str, Any]:
        if self._overlay is None:
            return {"ok": False}
        return self._overlay.minimize_window()

    def close_window(self) -> dict[str, Any]:
        if self._overlay is None:
            return {"ok": False}
        return self._overlay.close_window()

    def _call_on_loop(self, fn: Callable[[], Any], timeout: float = 10.0) -> Any:
        async def _runner() -> Any:
            res = fn()
            if inspect.isawaitable(res):
                return await res
            return res

        fut = asyncio.run_coroutine_threadsafe(_runner(), self._loop)
        return fut.result(timeout=timeout)

    def _current_snap(self) -> dict[str, Any]:
        if self._session is not None:
            return self._session.state_snapshot()
        if self._remote is not None:
            snap = dict(self._remote.state)
            snap["now_ms"] = self._remote.now_ms
            return snap
        return {}

    def _current_records(self) -> list[TraceRecord]:
        if self._session is not None:
            return list(self._session.trace.records)
        if self._remote is not None:
            return list(self._remote.records)
        return []

    def _profiles_enabled(self) -> bool:
        if self._session is not None:
            return self._profile_manager is not None
        if self._remote is not None:
            return bool(self._remote.profiles_enabled)
        return False

    def get_init(self) -> dict[str, Any]:
        def _read() -> dict[str, Any]:
            snap = self._current_snap()
            backend_name, is_llm = _backend_meta_from_snap(snap)
            return {
                "session_id": str(snap.get("session_id", "")),
                "profile_name": snap.get("profile_name"),
                "profiles_enabled": self._profiles_enabled(),
                "backend_name": backend_name,
                "is_llm": is_llm,
                "lab_url": self._lab_url,
                "now_ms": int(snap.get("now_ms", 0)),
                "attached": self._session is None,
                "channel": self._local_channel,
                "overlay": self.get_overlay_state(),
            }

        return self._call_on_loop(_read)

    def poll_events(self, after_seq: int = 0, session_id: str = "") -> dict[str, Any]:
        target_seq = max(0, int(after_seq))
        client_sid = str(session_id or "")

        def _poll() -> dict[str, Any]:
            snap = self._current_snap()
            cur_sid = str(snap.get("session_id", ""))
            is_reset = bool(client_sid and client_sid != cur_sid)
            cursor = 0 if is_reset else target_seq

            records = self._current_records()
            last_seq = records[-1].seq if records else 0
            events: list[dict[str, Any]] = []
            for rec in records:
                if rec.seq <= cursor:
                    continue
                item = project_trace_for_chat(rec, local_channel=self._local_channel)
                if item is not None:
                    events.append(item)

            backend_name, is_llm = _backend_meta_from_snap(snap)
            return {
                "reset": is_reset,
                "session_id": cur_sid,
                "profile_name": snap.get("profile_name"),
                "profiles_enabled": self._profiles_enabled(),
                "now_ms": int(snap.get("now_ms", 0)),
                "backend_name": backend_name,
                "is_llm": is_llm,
                "events": events,
                "last_seq": last_seq,
                "attached": self._session is None,
                "channel": self._local_channel,
            }

        return self._call_on_loop(_poll)

    def send_message(self, text: str) -> dict[str, Any]:
        clean = str(text or "").strip()
        if not clean:
            return {"ok": False}

        async def _send() -> dict[str, Any]:
            owner_meta = {
                "platform": "desktop",
                "channel_scope": "private",
                "sender_name": "主人",
                "sender_role": "owner",
            }
            if self._shell_client is not None and self._shell_client.is_connected:
                ok = await self._shell_client.send_sensory(
                    {
                        "modality": "text",
                        "stimulus_kind": "dialog",
                        "origin": self._local_channel,
                        "text": clean,
                        "meta": owner_meta,
                    },
                    wait_ack=True,
                )
                return {"ok": ok, "error": None if ok else "发送至大脑网关失败"}
            if self._session is not None:
                env = self._session.text_sensory.ingest(
                    clean,
                    stimulus_kind="dialog",
                    origin=self._local_channel,
                    extra_payload=owner_meta,
                )
                return {"ok": True, "signal_id": env.signal_id}
            return {"ok": False, "error": "当前未连上大脑网关"}

        return self._call_on_loop(_send)

    def reset_session(self) -> dict[str, Any]:
        if self._session is not None:
            return self._call_on_loop(lambda: self._session.reset())
        if self._remote is not None:
            return self._call_on_loop(
                lambda: self._remote.http_json("POST", "/api/command", {"cmd": "reset"})
            )
        return {"ok": False, "error": "未连接大脑"}

    def list_profiles(self) -> dict[str, Any]:
        if self._session is not None:
            if self._profile_manager is None:
                return {"ok": False, "error": "未启用多档管理"}
            pm = self._profile_manager

            def _list() -> dict[str, Any]:
                snap = self._session.state_snapshot()
                cur = str(snap.get("profile_name") or "")
                active = pm.get_active_env()
                items = [e.to_dict() for e in pm.list_envs()]
                return {"ok": True, "current": cur, "active": active, "profiles": items}

            return self._call_on_loop(_list)
        if self._remote is not None:
            return self._call_on_loop(lambda: self._remote.http_json("GET", "/api/profiles"))
        return {"ok": False, "error": "未启用多档管理"}

    def switch_profile(self, name: str, set_active: bool = True) -> dict[str, Any]:
        if self._session is not None:
            if self._profile_manager is None:
                return {"ok": False, "error": "未启用多档管理"}
            pm = self._profile_manager

            def _switch() -> dict[str, Any]:
                try:
                    clean = validate_env_name(name)
                    if not pm.env_exists(clean):
                        raise FileNotFoundError(f"存档环境 '{clean}' 不存在")
                    info = pm.set_active_env(clean) if set_active else pm.get_env_info(clean)
                    self._session.switch_data_dir(info.path, profile_name=info.name)
                    return {"ok": True, "profile": info.to_dict()}
                except (ValueError, FileNotFoundError, ProfileInUseError) as exc:
                    return {"ok": False, "error": str(exc)}

            return self._call_on_loop(_switch)
        if self._remote is not None:
            return self._call_on_loop(
                lambda: self._remote.http_json(
                    "POST",
                    "/api/profiles",
                    {"action": "switch", "name": name, "set_active": bool(set_active)},
                )
            )
        return {"ok": False, "error": "未启用多档管理"}

    def create_profile(self, name: str, clone_from: str = "", set_active: bool = True) -> dict[str, Any]:
        if self._session is not None:
            if self._profile_manager is None:
                return {"ok": False, "error": "未启用多档管理"}
            pm = self._profile_manager

            def _create() -> dict[str, Any]:
                try:
                    src = str(clone_from or "").strip() or None
                    info = pm.create_env(name, clone_from=src)
                    if set_active:
                        info = pm.set_active_env(info.name)
                    self._session.switch_data_dir(info.path, profile_name=info.name)
                    return {"ok": True, "profile": info.to_dict()}
                except (ValueError, FileExistsError, FileNotFoundError, ProfileInUseError) as exc:
                    return {"ok": False, "error": str(exc)}

            return self._call_on_loop(_create)
        if self._remote is not None:
            return self._call_on_loop(
                lambda: self._remote.http_json(
                    "POST",
                    "/api/profiles",
                    {
                        "action": "create",
                        "name": name,
                        "clone_from": str(clone_from or ""),
                        "set_active": bool(set_active),
                    },
                )
            )
        return {"ok": False, "error": "未启用多档管理"}

    def remove_profile(self, name: str) -> dict[str, Any]:
        if self._session is not None:
            if self._profile_manager is None:
                return {"ok": False, "error": "未启用多档管理"}
            pm = self._profile_manager

            def _remove() -> dict[str, Any]:
                try:
                    clean = validate_env_name(name)
                    cur = str(self._session.state_snapshot().get("profile_name") or "")
                    if clean == cur:
                        return {"ok": False, "error": "不能直接删除当前正在使用的档位，请先切换到其他档位"}
                    removed = pm.remove_env(clean)
                    if not removed:
                        return {"ok": False, "error": f"存档环境 '{clean}' 不存在"}
                    return {"ok": True, "active": pm.get_active_env()}
                except (ValueError, ProfileInUseError) as exc:
                    return {"ok": False, "error": str(exc)}

            return self._call_on_loop(_remove)
        if self._remote is not None:
            return self._call_on_loop(
                lambda: self._remote.http_json(
                    "POST",
                    "/api/profiles",
                    {"action": "remove", "name": name},
                )
            )
        return {"ok": False, "error": "未启用多档管理"}

    def open_lab(self) -> dict[str, Any]:
        if not self._lab_url:
            return {"ok": False}
        opened = bool(webbrowser.open(self._lab_url))
        return {"ok": opened, "url": self._lab_url}

    def capture_clip(self, duration_ms: int = 300_000, open_report: bool = True) -> dict[str, Any]:
        dur = max(0, int(duration_ms))
        if self._session is not None:
            def _clip() -> dict[str, Any]:
                recs = list(self._session.trace.records)
                if not recs:
                    return {"ok": False, "error": "当前没有可截取的记录"}
                snap = self._session.state_snapshot()
                sid = str(snap.get("session_id") or "chat")
                prof = str(snap.get("profile_name") or "")
                times = [r.timestamp_ms for r in recs]
                min_t, max_t = min(times), max(times)
                end_ms = max_t
                start_ms = max(min_t, end_ms - dur) if dur > 0 else min_t
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                clip_id = f"clip-{stamp}-{sid[:6]}"
                clips_root = (self._session.data_dir / "clips").resolve()
                out_dir = clips_root / clip_id
                suffix = 1
                while out_dir.exists():
                    suffix += 1
                    clip_id = f"clip-{stamp}-{sid[:6]}-{suffix}"
                    out_dir = clips_root / clip_id
                manifest = save_clip_bundle(
                    recs,
                    out_dir,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    session_id=sid,
                    profile_name=prof,
                )
                report_html = Path(manifest["files"]["report_html"]).resolve()
                if open_report:
                    webbrowser.open(report_html.as_uri())
                return {
                    "ok": True,
                    "clip_id": clip_id,
                    "clip_dir": str(out_dir),
                    "report_html": str(report_html),
                    "anomalies": int(manifest.get("anomaly_count", 0)),
                    "manifest": manifest,
                }

            return self._call_on_loop(_clip)

        if self._remote is not None:
            payload: dict[str, Any] = {"save": True}
            if dur > 0:
                payload["last_ms"] = dur
            res = self._call_on_loop(
                lambda: self._remote.http_json("POST", "/api/diagnostics/clip", payload)
            )
            if (
                open_report
                and isinstance(res, dict)
                and res.get("ok")
                and self._lab_url
                and isinstance(res.get("urls"), dict)
                and res["urls"].get("html")
            ):
                webbrowser.open(self._lab_url.rstrip("/") + str(res["urls"]["html"]))
            return res

        return {"ok": False, "error": "未连接大脑"}

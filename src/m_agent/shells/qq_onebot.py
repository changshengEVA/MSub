"""Zero-dependency OneBot v11 (NapCatQQ / Lagrange / LLOneBot) peripheral shell."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import re
import time
from typing import Any

from m_agent.adapters.config import QQShellConfig
from m_agent.gateway.websocket import WebSocketConnection, ws_connect_url
from m_agent.shells.base import GatewayShellClient

_CQ_RE = re.compile(r"\[CQ:([A-Za-z0-9_.-]+)(?:,([^\]]*))?\]")
_MAX_MSG_CACHE = 256


def _unescape_cq(text: str) -> str:
    return (
        text.replace("&#44;", ",")
        .replace("&#91;", "[")
        .replace("&#93;", "]")
        .replace("&amp;", "&")
    )


def _parse_cq_string(raw: str) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    pos = 0
    for m in _CQ_RE.finditer(raw):
        if m.start() > pos:
            segments.append({"type": "text", "data": {"text": _unescape_cq(raw[pos : m.start()])}})
        seg_type = m.group(1).strip().lower()
        data: dict[str, Any] = {}
        raw_params = m.group(2) or ""
        if raw_params:
            for item in raw_params.split(","):
                if "=" not in item:
                    continue
                k, v = item.split("=", 1)
                data[k.strip()] = _unescape_cq(v)
        segments.append({"type": seg_type, "data": data})
        pos = m.end()
    if pos < len(raw):
        segments.append({"type": "text", "data": {"text": _unescape_cq(raw[pos:])}})
    return segments


@dataclass(frozen=True)
class ParsedQQMessage:
    """Normalized representation of an incoming OneBot v11 message."""

    text: str
    mentioned_self: bool
    has_media: bool
    reply_id: str | None
    segments: list[dict[str, Any]]


def parse_onebot_message(
    message: Any,
    raw_message: str = "",
    *,
    self_id: str = "",
) -> ParsedQQMessage:
    """Parse OneBot v11 message in either Array segment format or CQ-code string format."""
    if isinstance(message, list):
        segments = [seg for seg in message if isinstance(seg, dict)]
    elif isinstance(message, str) and message:
        segments = _parse_cq_string(message)
    elif raw_message:
        segments = _parse_cq_string(raw_message)
    else:
        segments = []

    parts: list[str] = []
    mentioned_self = False
    has_media = False
    reply_id: str | None = None
    clean_self = str(self_id or "").strip()

    for seg in segments:
        stype = str(seg.get("type") or "").strip().lower()
        data = seg.get("data") if isinstance(seg.get("data"), dict) else {}

        if stype == "text":
            parts.append(str(data.get("text") or ""))
        elif stype == "at":
            qq = str(data.get("qq") or "").strip()
            if clean_self and qq == clean_self:
                mentioned_self = True
            elif qq == "all":
                parts.append("[@全体成员]")
            elif qq:
                name = str(data.get("name") or qq).strip()
                parts.append(f"[@{name}]")
        elif stype == "reply":
            rid = str(data.get("id") or "").strip()
            if rid:
                reply_id = rid
        elif stype == "face":
            parts.append("[QQ表情]")
        elif stype in ("image", "mface"):
            has_media = True
            summary = str(data.get("summary") or "").strip()
            parts.append(summary if summary else "[图片]")
        elif stype == "record":
            has_media = True
            parts.append("[语音消息]")
        elif stype == "video":
            has_media = True
            parts.append("[视频消息]")
        elif stype == "file":
            has_media = True
            fname = str(data.get("file") or data.get("name") or "").strip()
            parts.append(f"[文件: {fname}]" if fname else "[文件]")
        elif stype in ("json", "xml", "forward"):
            parts.append("[卡片/转发消息]")

    text = re.sub(r"[ \t]+", " ", "".join(parts)).strip()
    return ParsedQQMessage(
        text=text,
        mentioned_self=mentioned_self,
        has_media=has_media,
        reply_id=reply_id,
        segments=segments,
    )


class OneBotQQShell:
    """Stateless OneBot v11 Forward-WS bridge connecting QQ to M-Agent's ShellGateway.

    Zero prompts, zero memory, and zero artificial debounce delay live in this shell.
    """

    def __init__(
        self,
        config: QQShellConfig,
        *,
        allow_any_private: bool = False,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self._allow_any_private = bool(allow_any_private)
        self._log = log

        if (
            not self._allow_any_private
            and not config.primary_user
            and not config.allowed_users
            and not config.allowed_groups
        ):
            raise ValueError(
                "未配置 M_AGENT_QQ_PRIMARY_USER（或 ALLOWED_USERS / ALLOWED_GROUPS）。"
                "请先在 data/envs/<档名>/.env 或根目录 .env 中填写你的个人 QQ 号。"
            )

        self._base_ch = config.channel.strip().lower() or "im_qq"
        self._primary_user = config.primary_user or (
            config.allowed_users[0] if len(config.allowed_users) == 1 else ""
        )
        self._allowed_users: set[str] = set(config.allowed_users)
        if self._primary_user:
            self._allowed_users.add(self._primary_user)
        self._allowed_groups: set[str] = set(config.allowed_groups)

        # Channel <-> target mappings: channel_id -> ("private"|"group", id_str)
        self._channel_targets: dict[str, tuple[str, str]] = {}
        self._user_channels: dict[str, str] = {}
        self._group_channels: dict[str, str] = {}
        self._channel_descs: dict[str, str] = {}
        self._channel_meta: dict[str, dict[str, Any]] = {}

        if self._primary_user:
            self._bind_target(
                self._base_ch,
                "private",
                self._primary_user,
                f"QQ私聊（主人 {self._primary_user}）",
                meta={
                    "scope": "private",
                    "platform": "qq",
                    "target_id": self._primary_user,
                    "peer_role": "owner",
                    "topology": "1对1专属私聊（仅主人可见）",
                },
            )
        for uid in sorted(self._allowed_users):
            if uid == self._primary_user:
                continue
            ch_id = f"{self._base_ch}_u{uid}"
            self._bind_target(
                ch_id,
                "private",
                uid,
                f"QQ私聊（好友 {uid}）",
                meta={
                    "scope": "private",
                    "platform": "qq",
                    "target_id": uid,
                    "peer_role": "contact",
                    "topology": f"1对1专属私聊（仅好友 {uid} 可见）",
                },
            )
        for gid in sorted(self._allowed_groups):
            ch_id = f"{self._base_ch}_g{gid}"
            self._bind_target(
                ch_id,
                "group",
                gid,
                f"QQ群（{gid}）",
                meta={
                    "scope": "group",
                    "platform": "qq",
                    "target_id": gid,
                    "topology": "多人公开群聊（群内全员可见）",
                },
            )

        self.self_id: str = ""
        self.bot_nickname: str = ""
        self._boot_epoch: float = time.time()
        self._onebot_conn: WebSocketConnection | None = None
        self._stop_event = asyncio.Event()
        self._echo_seq: int = 0
        self._pending_echoes: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._msg_cache: OrderedDict[str, str] = OrderedDict()
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.onebot_connected_event = asyncio.Event()

        init_channels = dict(self._channel_descs) or {self._base_ch: "QQ私聊"}
        self.gateway = GatewayShellClient(
            config.gateway_url,
            channels=init_channels,
            channel_meta=self._channel_meta,
            modalities=("text",),
            streaming_output=False,
            on_action_output=self._handle_brain_output,
            log=log,
        )

    def _bind_target(
        self,
        channel_id: str,
        target_type: str,
        target_id: str,
        desc: str,
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self._channel_targets[channel_id] = (target_type, target_id)
        self._channel_descs[channel_id] = desc
        if meta is not None:
            self._channel_meta[channel_id] = dict(meta)
        elif channel_id not in self._channel_meta:
            self._channel_meta[channel_id] = {
                "scope": target_type,
                "platform": "qq",
                "target_id": target_id,
                "topology": (
                    "多人公开群聊（群内全员可见）"
                    if target_type == "group"
                    else f"1对1专属私聊（仅对象 {target_id} 可见）"
                ),
            }
        if target_type == "private":
            self._user_channels[target_id] = channel_id
        else:
            self._group_channels[target_id] = channel_id

    def _build_self_identity(self) -> dict[str, Any]:
        ident: dict[str, Any] = {"platform": "qq"}
        if self.self_id:
            ident["self_id"] = self.self_id
        if self.bot_nickname:
            ident["nickname"] = self.bot_nickname
        return ident

    def _cache_message(self, message_id: str | None, snippet: str) -> None:
        mid = str(message_id or "").strip()
        if not mid or not snippet:
            return
        self._msg_cache[mid] = snippet[:48]
        self._msg_cache.move_to_end(mid)
        while len(self._msg_cache) > _MAX_MSG_CACHE:
            self._msg_cache.popitem(last=False)

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    @property
    def is_onebot_connected(self) -> bool:
        return self._onebot_conn is not None and not self._onebot_conn.closed

    async def call_action(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 8.0,
    ) -> dict[str, Any]:
        conn = self._onebot_conn
        if conn is None or conn.closed:
            raise ConnectionError("OneBot WebSocket is not connected")
        self._echo_seq += 1
        echo = f"magent-{self._echo_seq}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_echoes[echo] = fut
        try:
            await conn.send_json({"action": action, "params": params or {}, "echo": echo})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_echoes.pop(echo, None)

    async def _enrich_after_connect(self) -> None:
        updated = False
        try:
            info = await self.call_action("get_login_info", timeout=5.0)
            data = info.get("data") if isinstance(info.get("data"), dict) else {}
            if data.get("user_id") is not None:
                self.self_id = str(data["user_id"])
                updated = True
            if data.get("nickname"):
                self.bot_nickname = str(data["nickname"])
                updated = True
            if self.self_id:
                self._log(f"[qq] 已识别 Bot 账号：{self.bot_nickname or 'Bot'}（{self.self_id}）")
        except Exception:
            pass

        for gid in sorted(self._allowed_groups):
            try:
                resp = await self.call_action(
                    "get_group_info",
                    {"group_id": int(gid) if gid.isdigit() else gid},
                    timeout=4.0,
                )
                gdata = resp.get("data") if isinstance(resp.get("data"), dict) else {}
                gname = str(gdata.get("group_name") or "").strip()
                if gname:
                    ch_id = self._group_channels.get(gid)
                    if ch_id:
                        self._channel_descs[ch_id] = f"QQ群：{gname}（{gid}）"
                        self._channel_meta.setdefault(
                            ch_id,
                            {
                                "scope": "group",
                                "platform": "qq",
                                "target_id": gid,
                                "topology": "多人公开群聊（群内全员可见）",
                            },
                        )["group_name"] = gname
                        updated = True
            except Exception:
                continue

        if updated:
            await self.gateway.update_channels(
                self._channel_descs,
                channel_meta=self._channel_meta,
                self_identity=self._build_self_identity() if (self.self_id or self.bot_nickname) else None,
            )

    async def _handle_onebot_event(self, msg: dict[str, Any]) -> None:
        # 1. Resolve RPC echo responses.
        if "echo" in msg and "post_type" not in msg:
            echo = str(msg.get("echo"))
            fut = self._pending_echoes.pop(echo, None)
            if fut is not None and not fut.done():
                fut.set_result(msg)
            return

        # 2. Opportunistically capture self_id.
        if not self.self_id and msg.get("self_id") is not None:
            self.self_id = str(msg["self_id"])

        # 3. Handle incoming user messages only (ignore meta heartbeats, notices, message_sent).
        if str(msg.get("post_type") or "") != "message":
            return

        uid = str(msg.get("user_id") or "").strip()
        if not uid or (self.self_id and uid == self.self_id):
            return

        # 4. Drop stale pre-boot historical backlog messages.
        raw_ts = msg.get("time")
        if isinstance(raw_ts, (int, float)) and 0 < float(raw_ts) < (self._boot_epoch - 5.0):
            return

        msg_type = str(msg.get("message_type") or "").strip().lower()
        origin_channel = ""
        if msg_type == "private":
            if not self._allow_any_private and uid not in self._allowed_users:
                return
            origin_channel = self._user_channels.get(uid, "")
            if not origin_channel:
                # Only reachable when allow_any_private=True.
                origin_channel = self._base_ch if not self._primary_user else f"{self._base_ch}_u{uid}"
                is_new_owner = not self._primary_user
                if is_new_owner:
                    self._primary_user = uid
                self._allowed_users.add(uid)
                self._bind_target(
                    origin_channel,
                    "private",
                    uid,
                    f"QQ私聊（{'主人' if is_new_owner else '好友'} {uid}）",
                    meta={
                        "scope": "private",
                        "platform": "qq",
                        "target_id": uid,
                        "peer_role": "owner" if is_new_owner else "contact",
                        "topology": (
                            "1对1专属私聊（仅主人可见）"
                            if is_new_owner
                            else f"1对1专属私聊（仅好友 {uid} 可见）"
                        ),
                    },
                )
                await self.gateway.update_channels(
                    self._channel_descs,
                    channel_meta=self._channel_meta,
                    self_identity=self._build_self_identity() if (self.self_id or self.bot_nickname) else None,
                )
        elif msg_type == "group":
            gid = str(msg.get("group_id") or "").strip()
            if not gid or gid not in self._allowed_groups:
                return
            origin_channel = self._group_channels.get(gid, "")
            if not origin_channel:
                return
        else:
            return

        parsed = parse_onebot_message(
            msg.get("message"),
            str(msg.get("raw_message") or ""),
            self_id=self.self_id,
        )
        if not parsed.text:
            return

        sender = msg.get("sender") if isinstance(msg.get("sender"), dict) else {}
        nick = str(sender.get("card") or sender.get("nickname") or uid).strip()
        mid = str(msg.get("message_id") or "").strip()

        quote_prefix = ""
        if parsed.reply_id:
            quoted = self._msg_cache.get(parsed.reply_id)
            if not quoted and self.is_onebot_connected:
                try:
                    q_resp = await self.call_action(
                        "get_msg",
                        {"message_id": int(parsed.reply_id) if parsed.reply_id.isdigit() else parsed.reply_id},
                        timeout=1.5,
                    )
                    q_data = q_resp.get("data") if isinstance(q_resp.get("data"), dict) else {}
                    q_parsed = parse_onebot_message(
                        q_data.get("message"),
                        str(q_data.get("raw_message") or ""),
                        self_id=self.self_id,
                    )
                    if q_parsed.text:
                        quoted = q_parsed.text
                        self._cache_message(parsed.reply_id, quoted)
                except Exception:
                    pass
            if quoted:
                quote_prefix = f"[引用「{quoted[:36]}」] "

        self._cache_message(mid, parsed.text)

        is_owner = bool(self._primary_user and uid == self._primary_user)
        channel_scope = "private" if msg_type == "private" else "group"
        if is_owner:
            sender_role = "owner"
        elif msg_type == "private":
            sender_role = "contact"
        else:
            sender_role = "member"

        body = f"{quote_prefix}{parsed.text}".strip()
        if msg_type == "private":
            stimulus_kind = "dialog"
            u0 = 0.85
        elif parsed.mentioned_self:
            stimulus_kind = "dialog"
            u0 = 0.85
        else:
            stimulus_kind = "env"
            u0 = 0.58

        meta: dict[str, Any] = {
            "platform": "qq",
            "message_type": msg_type,
            "channel_scope": channel_scope,
            "user_id": uid,
            "sender_id": uid,
            "sender_name": nick,
            "sender_role": sender_role,
            "mentioned_self": bool(parsed.mentioned_self),
            "message_id": mid,
            "has_media": bool(parsed.has_media),
            "raw_text": parsed.text,
        }
        if msg_type == "group":
            meta["group_id"] = str(msg.get("group_id") or "")

        await self.gateway.send_sensory(
            {
                "modality": "text",
                "text": body,
                "stimulus_kind": stimulus_kind,
                "origin": origin_channel,
                "u0": u0,
                "meta": meta,
            }
        )

    async def _report_send_failure(self, output_id: str, channel: str, reason: str) -> None:
        if output_id:
            await self.gateway.send_output_status(
                output_id,
                "failed",
                channel=channel,
                reason=reason,
            )
            return
        await self.gateway.send_sensory(
            {
                "modality": "text",
                "stimulus_kind": "system",
                "origin": channel,
                "text": f"（系统反馈）发往 {channel} 的 QQ 消息未送达：{reason}",
                "meta": {
                    "delivery_error": True,
                    "failed_channel": channel,
                    "failure_reason": reason,
                },
            }
        )

    async def _handle_brain_output(self, frame: dict[str, Any]) -> None:
        channel = str(frame.get("channel") or "").strip().lower()
        text = str(frame.get("text") or "").strip()
        output_id = str(frame.get("output_id") or "").strip()
        if not channel or not text:
            return
        target = self._channel_targets.get(channel)
        if target is None:
            return
        target_type, target_id = target

        if not self.is_onebot_connected:
            await self._report_send_failure(output_id, channel, "QQ 客户端当前未连接")
            return

        num_id: int | str = int(target_id) if target_id.isdigit() else target_id
        try:
            if target_type == "private":
                resp = await self.call_action(
                    "send_private_msg",
                    {"user_id": num_id, "message": text},
                    timeout=10.0,
                )
            else:
                resp = await self.call_action(
                    "send_group_msg",
                    {"group_id": num_id, "message": text},
                    timeout=10.0,
                )
            if isinstance(resp, dict) and resp.get("retcode", 0) == 0:
                rdata = resp.get("data") if isinstance(resp.get("data"), dict) else {}
                self._cache_message(str(rdata.get("message_id") or ""), text)
                if output_id:
                    await self.gateway.send_output_status(output_id, "completed", channel=channel)
                return
            err = str(resp.get("message") or resp.get("wording") or f"retcode={resp.get('retcode')}")
            await self._report_send_failure(output_id, channel, err)
        except Exception as exc:
            await self._report_send_failure(output_id, channel, f"{type(exc).__name__}: {exc}")

    async def _run_onebot_loop(self) -> None:
        backoff = 0.5
        headers = (
            {"Authorization": f"Bearer {self.config.token}"}
            if self.config.token
            else None
        )
        while not self._stop_event.is_set():
            conn: WebSocketConnection | None = None
            try:
                conn = await ws_connect_url(self.config.ws_url, extra_headers=headers, timeout=8.0)
                self._onebot_conn = conn
                self.onebot_connected_event.set()
                backoff = 0.5
                self._log(f"[qq] 已连接 OneBot WebSocket：{self.config.ws_url}")
                self._spawn(self._enrich_after_connect())

                while not conn.closed and not self._stop_event.is_set():
                    msg = await conn.recv_json()
                    if msg is None:
                        break
                    self._spawn(self._safe_handle_onebot_event(msg))
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._log(f"[qq] OneBot 连接中断（{type(exc).__name__}: {exc}），{backoff:.1f}s 后重试…")
            finally:
                self.onebot_connected_event.clear()
                self._onebot_conn = None
                for fut in self._pending_echoes.values():
                    if not fut.done():
                        fut.set_exception(ConnectionError("OneBot connection closed"))
                self._pending_echoes.clear()
                if conn is not None:
                    await conn.close()
            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(5.0, backoff * 2.0)

    async def _safe_handle_onebot_event(self, msg: dict[str, Any]) -> None:
        try:
            await self._handle_onebot_event(msg)
        except Exception as exc:
            self._log(f"[qq] 处理 OneBot 事件异常：{type(exc).__name__}: {exc}")

    def stop(self) -> None:
        self._stop_event.set()
        self.gateway.stop()
        if self._onebot_conn is not None and not self._onebot_conn.closed:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._onebot_conn.close())
            except RuntimeError:
                pass

    async def close(self) -> None:
        self._stop_event.set()
        await self.gateway.close()
        if self._onebot_conn is not None:
            await self._onebot_conn.close()
            self._onebot_conn = None
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            self._bg_tasks.clear()

    async def run_forever(self) -> None:
        self._boot_epoch = time.time()
        gw_task = asyncio.create_task(self.gateway.run_forever())
        ob_task = asyncio.create_task(self._run_onebot_loop())
        try:
            await asyncio.gather(gw_task, ob_task)
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            gw_task.cancel()
            ob_task.cancel()
            await asyncio.gather(gw_task, ob_task, return_exceptions=True)
            await self.close()

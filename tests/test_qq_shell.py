"""End-to-end tests for the zero-dependency OneBot v11 (NapCatQQ) QQ peripheral shell."""
from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any

from m_agent.adapters import LabConfig, QQShellConfig
from m_agent.gateway import WebSocketConnection, is_websocket_upgrade, ws_connect
from m_agent.lab import LabServer, LabSession
from m_agent.shells import OneBotQQShell, parse_onebot_message
from m_agent.subsystems import RecordingBackend


def test_parse_onebot_message_array_and_cq() -> None:
    arr_msg = [
        {"type": "reply", "data": {"id": "77"}},
        {"type": "at", "data": {"qq": "99999"}},
        {"type": "text", "data": {"text": " 你好呀 "}},
        {"type": "image", "data": {"summary": "[动画表情]"}},
        {"type": "face", "data": {"id": "12"}},
    ]
    parsed = parse_onebot_message(arr_msg, self_id="99999")
    assert parsed.mentioned_self is True
    assert parsed.reply_id == "77"
    assert parsed.has_media is True
    assert "你好呀" in parsed.text
    assert "[动画表情]" in parsed.text
    assert "[QQ表情]" in parsed.text

    cq_msg = "[CQ:at,qq=12345,name=Alice] 帮我看看 [CQ:image,file=a.png] a&#44;b"
    p_cq = parse_onebot_message(cq_msg, self_id="99999")
    assert p_cq.mentioned_self is False
    assert p_cq.has_media is True
    assert "[@Alice]" in p_cq.text
    assert "[图片]" in p_cq.text
    assert "a,b" in p_cq.text


def test_gateway_multi_channel_single_connection(tmp_path: Path) -> None:
    async def _run() -> None:
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
            seed_default_drive=False,
        )
        server = LabServer(session, host="127.0.0.1", port=0)
        await server.start()
        ws = None
        try:
            ws = await ws_connect("127.0.0.1", server.bound_port, "/ws/shell")
            await ws.recv_json()  # welcome
            await ws.send_json(
                {
                    "type": "register",
                    "channels": {
                        "im_qq": "QQ私聊（主人）",
                        "im_qq_g90001": "QQ群：测试群",
                    },
                    "req_id": 1,
                }
            )
            reg = await ws.recv_json()
            assert reg is not None and reg["ok"] is True
            assert set(reg["channels"].keys()) == {"im_qq", "im_qq_g90001"}
            assert set(session.consciousness.available_channels.keys()) == {"im_qq", "im_qq_g90001"}

            await ws.send_json(
                {
                    "type": "sensory",
                    "modality": "text",
                    "stimulus_kind": "dialog",
                    "origin": "im_qq_g90001",
                    "text": "群里问一下",
                    "req_id": 2,
                }
            )
            deadline = asyncio.get_running_loop().time() + 4.0
            got_out = None
            while asyncio.get_running_loop().time() < deadline:
                msg = await asyncio.wait_for(ws.recv_json(), timeout=3.0)
                assert msg is not None
                if msg.get("type") == "action_output":
                    got_out = msg
                    break
            assert got_out is not None
            assert got_out["channel"] == "im_qq_g90001"
            assert "群里问一下" in got_out["text"]
        finally:
            if ws is not None:
                await ws.close()
            await server.close()

    asyncio.run(_run())


class _MockOneBotServer:
    """Minimal RFC 6455 OneBot v11 server for end-to-end QQ shell verification."""

    def __init__(self, *, expected_token: str = "test-token") -> None:
        self.expected_token = expected_token
        self.auth_headers: list[str] = []
        self.actions: list[dict[str, Any]] = []
        self.conn: WebSocketConnection | None = None
        self.connected = asyncio.Event()
        self._server: asyncio.AbstractServer | None = None

    @property
    def port(self) -> int:
        assert self._server is not None and self._server.sockets
        return int(self._server.sockets[0].getsockname()[1])

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)

    async def close(self) -> None:
        if self.conn is not None:
            await self.conn.close()
            self.conn = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def push_event(self, event: dict[str, Any]) -> None:
        assert self.conn is not None
        await self.conn.send_json(event)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readline()  # GET ...
        headers: dict[str, str] = {}
        while True:
            line = await reader.readline()
            if not line or line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("latin-1")
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        auth = headers.get("authorization", "")
        self.auth_headers.append(auth)
        if not is_websocket_upgrade(headers) or auth != f"Bearer {self.expected_token}":
            writer.write(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            return

        conn = WebSocketConnection(reader, writer, is_client=False)
        await conn.accept_handshake(headers)
        self.conn = conn
        self.connected.set()

        try:
            while not conn.closed:
                msg = await conn.recv_json()
                if msg is None:
                    break
                self.actions.append(msg)
                action = str(msg.get("action") or "")
                echo = msg.get("echo")
                params = msg.get("params") or {}
                if action == "get_login_info":
                    data = {"user_id": 99999, "nickname": "M-Bot"}
                elif action == "get_group_info":
                    data = {"group_id": params.get("group_id"), "group_name": "测试群"}
                elif action == "get_msg":
                    data = {"message_id": params.get("message_id"), "raw_message": "上文引用原话"}
                elif action in ("send_private_msg", "send_group_msg"):
                    data = {"message_id": 500 + len(self.actions)}
                else:
                    data = {}
                await conn.send_json({"status": "ok", "retcode": 0, "data": data, "echo": echo})
        finally:
            await conn.close()


def test_qq_onebot_shell_end_to_end(tmp_path: Path) -> None:
    async def _run() -> None:
        mock_ob = _MockOneBotServer(expected_token="test-token")
        await mock_ob.start()
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
            seed_default_drive=False,
        )
        server = LabServer(session, host="127.0.0.1", port=0)
        await server.start()

        qq_cfg = QQShellConfig(
            ws_url=f"ws://127.0.0.1:{mock_ob.port}",
            token="test-token",
            primary_user="10001",
            allowed_users=("10001",),
            allowed_groups=("90001",),
            gateway_url=f"ws://127.0.0.1:{server.bound_port}/ws/shell",
            channel="im_qq",
        )
        shell = OneBotQQShell(qq_cfg, log=lambda _s: None)
        shell_task = asyncio.create_task(shell.run_forever())

        try:
            await asyncio.wait_for(mock_ob.connected.wait(), timeout=3.0)
            await asyncio.wait_for(shell.gateway.connected_event.wait(), timeout=3.0)
            await asyncio.sleep(0.15)  # allow get_login_info / get_group_info enrichment

            assert mock_ob.auth_headers == ["Bearer test-token"]
            assert shell.self_id == "99999"
            assert "测试群" in session.consciousness.available_channels.get("im_qq_g90001", "")

            now_ts = int(time.time())
            # 1. Filtered events: unauthorized private, unauthorized group, self-echo, stale backlog.
            await mock_ob.push_event(
                {"post_type": "message", "message_type": "private", "user_id": 88888, "raw_message": "陌生人", "time": now_ts}
            )
            await mock_ob.push_event(
                {"post_type": "message", "message_type": "group", "group_id": 77777, "user_id": 10001, "raw_message": "陌生群", "time": now_ts}
            )
            await mock_ob.push_event(
                {"post_type": "message", "message_type": "private", "user_id": 99999, "raw_message": "自己回声", "time": now_ts}
            )
            await mock_ob.push_event(
                {"post_type": "message", "message_type": "private", "user_id": 10001, "raw_message": "历史积压", "time": now_ts - 120}
            )
            await asyncio.sleep(0.15)
            sensory_records = [
                r for r in session.trace.records
                if r.event_type == "SIGNAL_EMITTED" and r.data.get("kind") == "sensory_onset"
            ]
            assert sensory_records == []

            # 2. Owner private message with quoted reply -> enters im_qq & sends private reply.
            await mock_ob.push_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "user_id": 10001,
                    "message_id": 101,
                    "message": [
                        {"type": "reply", "data": {"id": "77"}},
                        {"type": "text", "data": {"text": "你好机器人"}},
                    ],
                    "sender": {"nickname": "主人"},
                    "time": now_ts,
                }
            )
            deadline = asyncio.get_running_loop().time() + 4.0
            while asyncio.get_running_loop().time() < deadline:
                if any(a.get("action") == "send_private_msg" for a in mock_ob.actions):
                    break
                await asyncio.sleep(0.05)

            priv_sends = [a for a in mock_ob.actions if a.get("action") == "send_private_msg"]
            assert len(priv_sends) == 1
            assert priv_sends[0]["params"]["user_id"] == 10001
            assert "引用「上文引用原话」" in priv_sends[0]["params"]["message"]

            emitted_priv = [
                r for r in session.trace.records
                if r.event_type == "SIGNAL_EMITTED" and r.data.get("kind") == "sensory_onset"
            ]
            assert any("引用「上文引用原话」" in r.data["payload"]["text"] and "你好机器人" in r.data["payload"]["text"] for r in emitted_priv)

            # 3. Group non-@ -> env u0=0.58; group @self -> dialog u0=0.85 + send_group_msg.
            await mock_ob.push_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "group_id": 90001,
                    "user_id": 20002,
                    "message_id": 102,
                    "raw_message": "今天天气不错",
                    "sender": {"card": "群友甲"},
                    "time": now_ts,
                }
            )
            await mock_ob.push_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "group_id": 90001,
                    "user_id": 20002,
                    "message_id": 103,
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": "帮我看看"}},
                    ],
                    "sender": {"card": "群友甲"},
                    "time": now_ts,
                }
            )
            deadline = asyncio.get_running_loop().time() + 4.0
            while asyncio.get_running_loop().time() < deadline:
                if any(a.get("action") == "send_group_msg" for a in mock_ob.actions):
                    break
                await asyncio.sleep(0.05)

            grp_sends = [a for a in mock_ob.actions if a.get("action") == "send_group_msg"]
            assert len(grp_sends) == 1
            assert grp_sends[0]["params"]["group_id"] == 90001
            assert "帮我看看" in grp_sends[0]["params"]["message"]

            grp_env_sigs = [
                r for r in session.trace.records
                if r.event_type == "SIGNAL_EMITTED"
                and r.data.get("kind") == "sensory_onset"
                and "今天天气不错" in r.data.get("payload", {}).get("text", "")
            ]
            assert grp_env_sigs and grp_env_sigs[0].data["payload"]["channel"] == "env"
            assert abs(grp_env_sigs[0].data["u0"] - 0.58) < 1e-6

            # 4. Fast-forward clock to quiet night (Theta decays back to U_floor),
            # then proactive nocturnal drive naturally ignites and delivers to owner's QQ (10001).
            session.clock.skip_to(session.clock.now_ms() + 180_000)
            await asyncio.sleep(0.05)
            session.consciousness._backend = RecordingBackend(
                chunks=['<volition channel="im_qq">半夜想到明天早会，记得调闹钟</volition>']
            )
            before_count = len([a for a in mock_ob.actions if a.get("action") == "send_private_msg"])
            session.drive.add("明天早会闹钟还没设", last_fired_offset_ms=6 * 3_600_000)

            deadline = asyncio.get_running_loop().time() + 4.0
            while asyncio.get_running_loop().time() < deadline:
                if len([a for a in mock_ob.actions if a.get("action") == "send_private_msg"]) > before_count:
                    break
                await asyncio.sleep(0.05)

            priv_sends2 = [a for a in mock_ob.actions if a.get("action") == "send_private_msg"]
            assert len(priv_sends2) > before_count
            assert priv_sends2[-1]["params"]["user_id"] == 10001
            assert "明天早会" in priv_sends2[-1]["params"]["message"]
        finally:
            shell.stop()
            shell_task.cancel()
            await asyncio.gather(shell_task, return_exceptions=True)
            await shell.close()
            await server.close()
            await mock_ob.close()

    asyncio.run(_run())

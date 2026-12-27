"""Tests for 8 peer subsystems, consciousness channel routing, and WebSocket ShellGateway."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from m_agent.adapters import LabConfig
from m_agent.core import UnconsciousContainer, ValveParams, VirtualClock
from m_agent.gateway import ShellGateway, ws_connect
from m_agent.lab import LabServer, LabSession
from m_agent.subsystems import (
    ActionSubsystem,
    AuditorySensorySubsystem,
    ConsciousnessSubsystem,
    DriveSubsystem,
    IntentionSubsystem,
    KeywordMemoryStore,
    MemorySubsystem,
    RecordingBackend,
    SensorySubsystem,
    TextSensorySubsystem,
    VisualSensorySubsystem,
)
from m_agent.subsystems.consciousness import (
    SYSTEM_PROMPT,
    ClauseParser,
    build_system_prompt,
)


async def _recv_until(ws, pred, timeout: float = 4.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        rem = deadline - asyncio.get_running_loop().time()
        assert rem > 0, "Timed out waiting for matching WebSocket frame"
        msg = await asyncio.wait_for(ws.recv_json(), timeout=rem)
        assert msg is not None, "WebSocket closed unexpectedly while waiting for frame"
        if pred(msg):
            return msg


async def _http_get_json(port: int, path: str) -> dict:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".encode("ascii"))
    await writer.drain()
    raw = await reader.read()
    writer.close()
    await writer.wait_closed()
    _, _, body = raw.partition(b"\r\n\r\n")
    return json.loads(body.decode("utf-8"))


def test_eight_peer_subsystems_and_sensory_modalities(tmp_path: Path) -> None:
    assert SensorySubsystem is TextSensorySubsystem

    async def _run() -> None:
        session = await LabSession.create(LabConfig(), backend="template", memory="keyword", data_dir=tmp_path)
        try:
            names = [s.name for s in session.container.subsystems]
            assert len(names) == 9
            assert "sensory" in names
            assert "sensory_vision" in names
            assert "sensory_audio" in names
            assert "policy" in names
            assert isinstance(session.sensory, TextSensorySubsystem)
            assert isinstance(session.visual_sensory, VisualSensorySubsystem)
            assert isinstance(session.auditory_sensory, AuditorySensorySubsystem)

            e_txt = session.sensory.ingest("你好", channel="dialog", origin="im_qq")
            e_vis = session.visual_sensory.ingest("用户举起了咖啡杯", origin="avatar_desktop")
            e_aud = session.auditory_sensory.ingest("等一下", origin="avatar_desktop", emotion_hint="urgent")

            assert e_txt.payload["modality"] == "text"
            assert e_txt.payload["origin"] == "im_qq"
            assert e_vis.payload["modality"] == "vision"
            assert e_vis.payload["origin"] == "avatar_desktop"
            assert e_aud.payload["modality"] == "audio"
            assert e_aud.payload["emotion_hint"] == "urgent"
        finally:
            session.close()

    asyncio.run(_run())


def test_text_sensory_percept_coalescing_before_ignition() -> None:
    clock = VirtualClock(start_ms=0)
    sensory = TextSensorySubsystem()
    # High-threshold valve keeps the pulse pending so coalescing updates in place before discharge.
    container = UnconsciousContainer(
        clock,
        [sensory],
        params=ValveParams(u_floor=0.95, beta=0.20, theta_max=0.95),
    )

    e1 = sensory.ingest("第一句", channel="dialog", origin="im_qq", percept_id="msg-1", coalesce=True, u0=0.50)
    e2 = sensory.ingest("第一句 补充内容", channel="dialog", origin="im_qq", percept_id="msg-1", coalesce=True, u0=0.60)
    assert e1.signal_id == e2.signal_id
    assert e2.payload["text"] == "第一句 补充内容"
    assert e2.u0 == 0.60
    assert len(sensory.observe_envelopes(0)) == 1
    assert container.broadcast_count == 0


def test_clause_parser_and_context_pruner_channel_transparency() -> None:
    parser = ClauseParser()
    clauses = parser.feed('<volition channel="im_qq" emotion="gentle">晚安，早点休息</volition>')
    clauses.extend(parser.flush())
    assert len(clauses) == 1
    assert clauses[0].kind == "volition"
    assert clauses[0].channel == "im_qq"
    assert clauses[0].emotion == "gentle"
    assert clauses[0].text == "晚安，早点休息"

    # When no external shells are online, build_system_prompt(None) stays exact.
    assert build_system_prompt(None) == SYSTEM_PROMPT
    prompt_with_channels = build_system_prompt(
        "简洁自然",
        available_channels={"im_qq": "QQ 私聊", "avatar_desktop": "桌面语音形象"},
    )
    assert "【当前在线外显通道】" in prompt_with_channels
    assert "im_qq: QQ 私聊" in prompt_with_channels
    assert "avatar_desktop: 桌面语音形象" in prompt_with_channels
    assert "【主体人格与表达底色】" in prompt_with_channels

    clock = VirtualClock(start_ms=0)
    sensory = TextSensorySubsystem()
    visual = VisualSensorySubsystem()
    audio = AuditorySensorySubsystem()
    rec = RecordingBackend(chunks=['<volition channel="im_qq">收到QQ</volition>'])
    cons = ConsciousnessSubsystem(rec, available_channels={"im_qq": "QQ 私聊"})
    act = ActionSubsystem()
    UnconsciousContainer(clock, [sensory, visual, audio, cons, act])

    visual.ingest("屏幕出现报错弹窗", origin="avatar_desktop", u0=0.60, p0=0.80)
    sensory.ingest("在吗？", channel="dialog", origin="im_qq", u0=0.90)
    clock.advance_to(1600)

    assert rec.requests
    user_msg = rec.requests[0].messages[1]["content"]
    assert "当前焦点 [感官余音 · 来自 im_qq]" in user_msg
    assert "【当前在线外显通道】" in rec.requests[0].messages[0]["content"]
    assert act.outputs and act.outputs[0][2]["channel"] == "im_qq"


def test_nocturnal_drive_proactive_message_not_blocked(tmp_path: Path) -> None:
    async def _run() -> None:
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
            seed_default_drive=False,
        )
        # Swap consciousness backend to a scripted backend that proactively sends to im_qq on drive ignition.
        rec = RecordingBackend(
            chunks=['<volition channel="im_qq" emotion="warm">半夜想到明天面试，记得早点睡</volition>']
        )
        session.consciousness._backend = rec
        gateway = ShellGateway(session)
        try:
            class _FakeConn:
                closed = False
                def __init__(self) -> None:
                    self.sent: list[dict] = []
                async def send_json(self, obj: dict) -> None:
                    self.sent.append(obj)
                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True

            fake_conn = _FakeConn()
            from m_agent.gateway.hub import _ShellClient
            cli = _ShellClient(shell_id="s1", conn=fake_conn)  # type: ignore[arg-type]
            gateway._clients[cli.shell_id] = cli
            gateway._handle_message(
                cli,
                {"type": "register", "channel": "im_qq", "description": "QQ 私聊", "modalities": ["text"]},
            )

            # Nocturnal drive triggers immediately when quiet (last_fired long ago).
            session.drive.add("明天早上面试还没准备完", last_fired_offset_ms=6 * 3_600_000)
            deadline = asyncio.get_running_loop().time() + 3.0
            while asyncio.get_running_loop().time() < deadline:
                if any(m.get("type") == "action_output" for m in fake_conn.sent):
                    break
                await asyncio.sleep(0.05)

            action_frames = [m for m in fake_conn.sent if m.get("type") == "action_output"]
            assert len(action_frames) == 1
            assert action_frames[0]["channel"] == "im_qq"
            assert action_frames[0]["emotion"] == "warm"
            assert "明天面试" in action_frames[0]["text"]
        finally:
            await gateway.close()
            session.close()

    asyncio.run(_run())


def test_offline_and_missing_channel_obstacle_feedback_with_loop_guard(tmp_path: Path) -> None:
    async def _run() -> None:
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
            seed_default_drive=False,
        )
        # First reply targets offline "im_tg"; second reply (to delivery error) again omits channel -> loop guard stops.
        class _ScriptedBackend:
            def __init__(self) -> None:
                self.calls = 0
            async def stream(self, req):
                self.calls += 1
                if self.calls == 1:
                    yield '<volition channel="im_tg">发给TG</volition>'
                elif self.calls == 2:
                    yield "<volition>漏写通道的回复</volition>"

        backend = _ScriptedBackend()
        session.consciousness._backend = backend
        gateway = ShellGateway(session)
        try:
            class _FakeConn:
                closed = False
                def __init__(self) -> None:
                    self.sent: list[dict] = []
                async def send_json(self, obj: dict) -> None:
                    self.sent.append(obj)
                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True

            fake_conn = _FakeConn()
            from m_agent.gateway.hub import _ShellClient
            cli = _ShellClient(shell_id="s1", conn=fake_conn)  # type: ignore[arg-type]
            gateway._clients[cli.shell_id] = cli
            gateway._handle_message(cli, {"type": "register", "channel": "im_qq", "description": "QQ"})

            session.sensory.ingest("帮我发消息给TG", channel="dialog", origin="im_qq")
            deadline = asyncio.get_running_loop().time() + 3.0
            while asyncio.get_running_loop().time() < deadline:
                if backend.calls >= 2 and any(
                    r.event_type == "SIGNAL_EMITTED"
                    and isinstance(r.data.get("payload"), dict)
                    and r.data["payload"].get("channel") == "system"
                    for r in session.trace.records
                ):
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.8)  # allow second gated volition to attempt delivery and hit loop guard

            # Must NOT misroute to im_qq.
            assert [m for m in fake_conn.sent if m.get("type") == "action_output"] == []
            # Exactly one system obstacle feedback emitted (loop guard prevented recursion on call 2).
            sys_msgs = [
                r
                for r in session.trace.records
                if r.event_type == "SIGNAL_EMITTED"
                and isinstance(r.data.get("payload"), dict)
                and r.data["payload"].get("channel") == "system"
            ]
            assert len(sys_msgs) == 1
            assert "im_tg" in sys_msgs[0].data["payload"]["text"]
            assert "im_qq" in sys_msgs[0].data["payload"]["text"]
        finally:
            await gateway.close()
            session.close()

    asyncio.run(_run())


def test_action_in_flight_speech_copy_hold_and_interrupt() -> None:
    clock = VirtualClock(start_ms=0)
    sensory = TextSensorySubsystem()
    cons = ConsciousnessSubsystem(RecordingBackend(chunks=['<volition channel="avatar_desktop">上午去东门，下午去看展</volition>']))
    act = ActionSubsystem()
    UnconsciousContainer(clock, [sensory, cons, act])

    sensory.ingest("今天怎么安排？", channel="dialog", origin="avatar_desktop")
    # At +800ms the speech volition is still inside its extended two-stage cooling-off window.
    clock.advance_to(800)
    assert len(act.outputs) == 0

    clock.advance_to(1500)
    assert len(act.outputs) == 1
    out_id = act.outputs[0][2]["output_id"]

    assert act.hold_speech_output(out_id, in_flight_tau_p_ms=30_000.0) is True
    # Still strongly present after 10s (would have decayed much faster at tau_p=6s).
    envs_10s = act.observe_envelopes(11_500)
    assert len(envs_10s) == 1
    assert envs_10s[0].payload.get("in_flight") is True

    clock.advance_to(11_500)
    assert act.complete_speech_output(out_id, interrupted=True, spoken_text="上午去东门") is True
    envs_after = act.observe_envelopes(11_500)
    assert envs_after[0].payload["interrupted"] is True
    assert envs_after[0].payload["spoken_text"] == "上午去东门"
    assert "仅说出：上午去东门" in envs_after[0].payload["text"]
    assert "in_flight" not in envs_after[0].payload


def test_websocket_shell_gateway_end_to_end(tmp_path: Path) -> None:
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
        port = server.bound_port
        ws_qq = None
        ws_avatar = None
        try:
            ws_qq = await ws_connect("127.0.0.1", port, "/ws/shell")
            w_qq = await _recv_until(ws_qq, lambda m: m.get("type") == "welcome")
            assert w_qq["online_channels"] == {}

            await ws_qq.send_json(
                {"type": "register", "channel": "im_qq", "description": "QQ 私聊", "modalities": ["text"], "req_id": 1}
            )
            reg_qq = await _recv_until(ws_qq, lambda m: m.get("type") == "registered")
            assert reg_qq["ok"] is True and reg_qq["req_id"] == 1

            ws_avatar = await ws_connect("127.0.0.1", port, "/ws/shell")
            await _recv_until(ws_avatar, lambda m: m.get("type") == "welcome")
            await ws_avatar.send_json(
                {
                    "type": "register",
                    "channel": "avatar_desktop",
                    "description": "桌面语音形象",
                    "modalities": ["text", "audio", "vision"],
                    "streaming_output": True,
                    "req_id": 2,
                }
            )
            await _recv_until(ws_avatar, lambda m: m.get("type") == "registered")

            # Verify HTTP /api/shells reports both registered shells.
            shells_info = await _http_get_json(port, "/api/shells")
            assert shells_info["ok"] is True
            assert set(shells_info["shells"]["channels"].keys()) == {"im_qq", "avatar_desktop"}

            # 1. Text message from QQ -> TemplateBackend emits <volition channel="im_qq"> -> delivered to QQ only.
            await ws_qq.send_json({"type": "sensory", "modality": "text", "text": "在QQ问个好", "req_id": 3})
            ack = await _recv_until(ws_qq, lambda m: m.get("type") == "ack" and m.get("req_id") == 3)
            assert ack["ok"] is True

            out_qq = await _recv_until(ws_qq, lambda m: m.get("type") == "action_output")
            assert out_qq["channel"] == "im_qq"
            assert "在QQ问个好" in out_qq["text"]

            # 2. Audio dialog from streaming avatar shell -> holds output in flight -> percept_activity triggers interrupt_output.
            await ws_avatar.send_json(
                {"type": "sensory", "modality": "audio", "text": "语音问路", "emotion_hint": "curious", "req_id": 4}
            )
            await _recv_until(ws_avatar, lambda m: m.get("type") == "ack" and m.get("req_id") == 4)
            out_av = await _recv_until(ws_avatar, lambda m: m.get("type") == "action_output")
            assert out_av["channel"] == "avatar_desktop"
            out_id = out_av["output_id"]

            await ws_avatar.send_json({"type": "percept_activity", "activity": "speech_start", "req_id": 5})
            intr = await _recv_until(ws_avatar, lambda m: m.get("type") == "interrupt_output")
            assert intr["output_id"] == out_id
            assert "percept_activity" in intr["reason"]

            await ws_avatar.send_json(
                {"type": "output_status", "output_id": out_id, "status": "interrupted", "spoken_text": "（回应）收到", "req_id": 6}
            )
            ack_st = await _recv_until(ws_avatar, lambda m: m.get("type") == "ack" and m.get("req_id") == 6)
            assert ack_st["ok"] is True

            # Verify EFFERENCE_COPY on ActionSubsystem reflects truncation.
            matching_copies = [
                env for env in session.action.observe_envelopes(session.clock.now_ms())
                if env.payload.get("output_id") == out_id
            ]
            assert matching_copies and matching_copies[0].payload.get("interrupted") is True
            assert matching_copies[0].payload.get("spoken_text") == "（回应）收到"

            # Close avatar and verify channel list updates.
            await ws_avatar.close()
            ws_avatar = None
            upd = await _recv_until(ws_qq, lambda m: m.get("type") == "channels_updated")
            assert "avatar_desktop" not in upd["online_channels"]
            assert "im_qq" in upd["online_channels"]
        finally:
            if ws_avatar is not None:
                await ws_avatar.close()
            if ws_qq is not None:
                await ws_qq.close()
            await server.close()

    asyncio.run(_run())

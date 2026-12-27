"""Headless unit and integration tests for the standalone desktop chat window."""
from __future__ import annotations

import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, build_opener

from m_agent.adapters import Endpoint, LabConfig
from m_agent.chat import (
    BackgroundChatRuntime,
    load_chat_html,
    project_trace_for_chat,
    resolve_chat_backend,
)
from m_agent.core.trace import TraceRecord
from m_agent.profiles import ProfileManager


def test_project_trace_for_chat() -> None:
    # User dialog
    r_user = TraceRecord(
        1,
        "SIGNAL_EMITTED",
        100,
        {"kind": "sensory_onset", "payload": {"channel": "dialog", "text": "你好"}},
    )
    assert project_trace_for_chat(r_user) == {"seq": 1, "t": 100, "role": "user", "text": "你好"}

    # Tool return
    r_tool_ret = TraceRecord(
        2,
        "SIGNAL_EMITTED",
        200,
        {"kind": "sensory_onset", "payload": {"channel": "tool", "text": "查到记录"}},
    )
    assert project_trace_for_chat(r_tool_ret) == {
        "seq": 2,
        "t": 200,
        "role": "inner",
        "tag": "返回",
        "text": "查到记录",
    }

    # Ambient env / other event
    r_env = TraceRecord(
        3,
        "SIGNAL_EMITTED",
        300,
        {"kind": "sensory_onset", "payload": {"channel": "env", "text": "风声"}},
    )
    assert project_trace_for_chat(r_env) == {"seq": 3, "t": 300, "role": "inner", "tag": "环境", "text": "风声"}

    r_work = TraceRecord(
        4,
        "SIGNAL_EMITTED",
        400,
        {"kind": "sensory_onset", "payload": {"channel": "work", "text": "报错"}},
    )
    assert project_trace_for_chat(r_work) == {"seq": 4, "t": 400, "role": "inner", "tag": "事件", "text": "报错"}

    # Thought and memory echo strip leading labels
    r_thought = TraceRecord(
        5,
        "SIGNAL_EMITTED",
        500,
        {"kind": "thought", "payload": {"text": "（默念）先想想看"}},
    )
    assert project_trace_for_chat(r_thought) == {
        "seq": 5,
        "t": 500,
        "role": "inner",
        "tag": "默念",
        "text": "先想想看",
    }

    r_echo = TraceRecord(
        6,
        "SIGNAL_EMITTED",
        600,
        {"kind": "memory_echo", "payload": {"text": "（记忆回声）上次提过"}},
    )
    assert project_trace_for_chat(r_echo) == {
        "seq": 6,
        "t": 600,
        "role": "inner",
        "tag": "回声",
        "text": "上次提过",
    }

    # Volition / efference_copy / drive / intention signals stay hidden in SIGNAL_EMITTED
    for kind in ("volition", "efference_copy", "episodic_intention", "long_term_drive"):
        rec = TraceRecord(7, "SIGNAL_EMITTED", 700, {"kind": kind, "payload": {"text": "x"}})
        assert project_trace_for_chat(rec) is None

    # ACTION_OUTPUT speech vs tool call
    r_speak = TraceRecord(8, "ACTION_OUTPUT", 800, {"text": "在的"})
    assert project_trace_for_chat(r_speak) == {"seq": 8, "t": 800, "role": "agent", "text": "在的"}

    r_tool_call = TraceRecord(9, "ACTION_OUTPUT", 900, {"text": "三苏祠", "tool": "recall"})
    assert project_trace_for_chat(r_tool_call) == {
        "seq": 9,
        "t": 900,
        "role": "inner",
        "tag": "工具·recall",
        "text": "三苏祠",
    }

    r_tool_empty = TraceRecord(9, "ACTION_OUTPUT", 905, {"text": "", "tool": "clock"})
    assert project_trace_for_chat(r_tool_empty) == {
        "seq": 9,
        "t": 905,
        "role": "inner",
        "tag": "工具·clock",
        "text": "",
    }

    # Interrupt and error
    r_int = TraceRecord(10, "STREAM_INTERRUPTED", 1000, {"prefix_len": 12})
    assert project_trace_for_chat(r_int) == {
        "seq": 10,
        "t": 1000,
        "role": "inner",
        "tag": "打断",
        "text": "保留 12 字续写",
    }

    r_err = TraceRecord(11, "SUBSYSTEM_ERROR", 1100, {"source": "memory", "error": "timeout"})
    assert project_trace_for_chat(r_err) == {
        "seq": 11,
        "t": 1100,
        "role": "error",
        "text": "memory: timeout",
    }

    # Mechanical trace records are ignored
    for ev_type in ("IGNITION_BROADCAST", "ENVELOPE_UPDATED", "SIGNAL_REMOVED", "KAPPA_CLOSED", "IDLE_SLEEP", "PARAMS_CHANGED", "NOTE"):
        assert project_trace_for_chat(TraceRecord(12, ev_type, 1200, {})) is None


def test_resolve_chat_backend() -> None:
    empty_cfg = LabConfig()
    assert resolve_chat_backend("auto", empty_cfg) == "template"
    assert resolve_chat_backend("template", empty_cfg) == "template"

    llm_cfg = LabConfig(llm=Endpoint("https://api.example.com/v1", "demo-chat", "sk-abc"))
    assert resolve_chat_backend("auto", llm_cfg) == "llm"
    assert resolve_chat_backend("template", llm_cfg) == "template"


def test_background_chat_runtime_shared_session_and_reset(tmp_path: Path) -> None:
    runtime = BackgroundChatRuntime(
        LabConfig(),
        backend="template",
        memory="keyword",
        data_dir=tmp_path,
        enable_lab=True,
        lab_port=0,
        random_env=False,
    )
    bridge = runtime.start()
    try:
        info = bridge.get_init()
        assert info["backend_name"] == "template"
        assert info["is_llm"] is False
        assert info["lab_url"] is not None
        assert info["session_id"]

        # Confirm background LabServer exposes the exact same session and env_random=False.
        opener = build_opener(ProxyHandler({}))
        with opener.open(info["lab_url"] + "/api/state", timeout=5.0) as resp:
            lab_state = json.loads(resp.read().decode("utf-8"))
        assert lab_state["session_id"] == info["session_id"]
        assert lab_state["env_random_enabled"] is False

        # Send dialog message and wait for TemplateBackend reply.
        assert bridge.send_message("   ") == {"ok": False}
        send_res = bridge.send_message("三苏祠怎么走？")
        assert send_res.get("ok") is True

        collected = []
        last_seq = 0
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            res = bridge.poll_events(last_seq, info["session_id"])
            assert res["reset"] is False
            collected.extend(res["events"])
            last_seq = res["last_seq"]
            roles = {ev["role"] for ev in collected}
            if {"user", "agent", "inner"}.issubset(roles):
                break
            time.sleep(0.05)

        roles_seq = [ev["role"] for ev in collected]
        assert "user" in roles_seq
        assert "agent" in roles_seq
        assert "inner" in roles_seq
        assert roles_seq.index("user") < roles_seq.index("agent")
        assert any(ev["role"] == "user" and ev["text"] == "三苏祠怎么走？" for ev in collected)
        assert any(ev["role"] == "agent" and "三苏祠" in ev["text"] for ev in collected)

        # Reset session and verify poll_events reports reset=True with new session_id.
        old_sid = info["session_id"]
        reset_res = bridge.reset_session()
        assert reset_res.get("ok") is True
        after_reset = bridge.poll_events(last_seq, old_sid)
        assert after_reset["reset"] is True
        assert after_reset["session_id"] != old_sid
    finally:
        runtime.stop()


def test_chat_html_minimal_personal_constraints() -> None:
    html = load_chat_html()
    assert "<title>M-Agent</title>" in html
    assert "http://" not in html and "https://" not in html
    assert "body:not(.show-inner) .inner-row" in html
    assert "e.isComposing" in html
    assert 'placeholder=""' in html
    assert '<main id="messages"></main>' in html
    for banned in ("欢迎使用", "去中心化", "无意识", "连续意识流"):
        assert banned not in html


def test_background_chat_runtime_profiles_and_no_default_drive(tmp_path: Path) -> None:
    pm = ProfileManager(tmp_path / "data")
    main_info = pm.resolve_for_chat()
    assert main_info.name == "main"

    runtime = BackgroundChatRuntime(
        LabConfig(),
        backend="template",
        memory="keyword",
        data_dir=main_info.path,
        enable_lab=False,
        random_env=False,
        profile_manager=pm,
        profile_name=main_info.name,
        shared_gmail_dir=pm.shared_gmail_dir,
        seed_default_drive=False,
    )
    bridge = runtime.start()
    try:
        init = bridge.get_init()
        assert init["profile_name"] == "main"
        assert init["profiles_enabled"] is True

        # Default demo drive MUST NOT be injected in chat mode.
        assert runtime.session is not None
        assert runtime.session.drive.observe_envelopes(runtime.session.clock.now_ms()) == []

        # Create & switch to a cloned profile.
        created = bridge.create_profile("日常2", clone_from="main")
        assert created["ok"] is True
        assert created["profile"]["name"] == "日常2"
        assert bridge.get_init()["profile_name"] == "日常2"
        assert pm.get_active_env() == "日常2"

        # Cannot remove currently active in-use profile.
        rm_cur = bridge.remove_profile("日常2")
        assert rm_cur["ok"] is False

        # Switch back to main and remove 日常2.
        sw = bridge.switch_profile("main")
        assert sw["ok"] is True
        assert bridge.get_init()["profile_name"] == "main"
        rm_old = bridge.remove_profile("日常2")
        assert rm_old["ok"] is True

        listed = bridge.list_profiles()
        assert listed["ok"] is True
        assert listed["current"] == "main"
        assert all(p["name"] != "日常2" for p in listed["profiles"])
    finally:
        runtime.stop()


def test_project_trace_for_chat_multi_channel_isolation() -> None:
    # Local chat_desktop dialog and replies remain primary user/agent bubbles.
    r_local_in = TraceRecord(
        1,
        "SIGNAL_EMITTED",
        100,
        {
            "kind": "sensory_onset",
            "payload": {"channel": "dialog", "origin": "chat_desktop", "sender_name": "主人", "text": "桌面你好"},
        },
    )
    assert project_trace_for_chat(r_local_in, local_channel="chat_desktop") == {
        "seq": 1,
        "t": 100,
        "role": "user",
        "text": "桌面你好",
    }

    r_local_out = TraceRecord(2, "ACTION_OUTPUT", 200, {"text": "在电脑前呢", "channel": "chat_desktop"})
    assert project_trace_for_chat(r_local_out, local_channel="chat_desktop") == {
        "seq": 2,
        "t": 200,
        "role": "agent",
        "text": "在电脑前呢",
    }

    # External QQ dialog/env/action_output fold into role="inner" with clear tags.
    r_qq_in = TraceRecord(
        3,
        "SIGNAL_EMITTED",
        300,
        {
            "kind": "sensory_onset",
            "payload": {"channel": "dialog", "origin": "im_qq", "sender_name": "主人", "text": "手机发来的"},
        },
    )
    assert project_trace_for_chat(r_qq_in, local_channel="chat_desktop") == {
        "seq": 3,
        "t": 300,
        "role": "inner",
        "tag": "外部·im_qq",
        "text": "主人: 手机发来的",
    }

    r_grp_env = TraceRecord(
        4,
        "SIGNAL_EMITTED",
        400,
        {
            "kind": "sensory_onset",
            "payload": {"channel": "env", "origin": "im_qq_g90001", "sender_name": "群友", "text": "晚上好"},
        },
    )
    assert project_trace_for_chat(r_grp_env, local_channel="chat_desktop") == {
        "seq": 4,
        "t": 400,
        "role": "inner",
        "tag": "环境·im_qq_g90001",
        "text": "群友: 晚上好",
    }

    r_qq_out = TraceRecord(5, "ACTION_OUTPUT", 500, {"text": "回QQ私聊", "channel": "im_qq"})
    assert project_trace_for_chat(r_qq_out, local_channel="chat_desktop") == {
        "seq": 5,
        "t": 500,
        "role": "inner",
        "tag": "发往·im_qq",
        "text": "回QQ私聊",
    }


def test_chat_auto_attaches_to_running_serve_and_routes_across_multiple_shells(tmp_path: Path) -> None:
    import asyncio
    import threading
    from m_agent.lab import LabServer, LabSession
    from m_agent.shells import GatewayShellClient

    pm = ProfileManager(tmp_path / "data")
    main_info = pm.resolve_for_chat("main")

    ready = threading.Event()
    stop_evt_box: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}
    qq_received: list[dict] = []
    srv_box: dict[str, LabServer] = {}
    sess_box: dict[str, LabSession] = {}
    qq_box: dict[str, GatewayShellClient] = {}

    class _CrossChannelBackend:
        async def stream(self, request):
            origin = str(request.focus.payload.get("origin") or "")
            if origin == "im_qq_g90001":
                yield '<volition channel="chat_desktop">群里不方便说，发到电脑窗口告诉你</volition>'
            elif origin == "im_qq":
                yield '<volition channel="im_qq">QQ私聊收到啦</volition>'
            else:
                yield '<volition channel="chat_desktop">桌面收到啦</volition>'

    def _run_serve_thread() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_ev = asyncio.Event()
        stop_evt_box["srv"] = (loop, stop_ev)

        async def _main() -> None:
            session = await LabSession.create(
                LabConfig(),
                backend="template",
                memory="keyword",
                data_dir=main_info.path,
                profile_name="main",
                env_random=False,
                seed_default_drive=False,
            )
            session.consciousness._backend = _CrossChannelBackend()
            server = LabServer(session, host="127.0.0.1", port=0, profile_manager=pm)
            await server.start()
            srv_box["server"] = server
            sess_box["session"] = session

            gw_url = f"ws://127.0.0.1:{server.bound_port}/ws/shell"

            async def _on_qq_out(frame: dict) -> None:
                qq_received.append(frame)

            qq_cli = GatewayShellClient(
                gw_url,
                channels={"im_qq": "QQ私聊（主人）", "im_qq_g90001": "QQ群（90001）"},
                channel_meta={
                    "im_qq": {"scope": "private"},
                    "im_qq_g90001": {"scope": "group"},
                },
                modalities=("text",),
                on_action_output=_on_qq_out,
                log=lambda _m: None,
            )
            qq_box["cli"] = qq_cli
            qq_task = asyncio.create_task(qq_cli.run_forever())
            await asyncio.wait_for(qq_cli.connected_event.wait(), timeout=3.0)
            ready.set()
            try:
                await stop_ev.wait()
            finally:
                await qq_cli.close()
                qq_task.cancel()
                await asyncio.gather(qq_task, return_exceptions=True)
                await server.close()

        loop.run_until_complete(_main())
        loop.close()

    t = threading.Thread(target=_run_serve_thread, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)

    runtime = BackgroundChatRuntime(
        LabConfig(),
        data_dir=main_info.path,
        profile_name="main",
        attach_mode="auto",
    )
    try:
        bridge = runtime.start()
        assert runtime.is_attached is True
        assert runtime.session is None
        init = bridge.get_init()
        assert init["attached"] is True
        assert init["channel"] == "chat_desktop"
        assert init["profiles_enabled"] is True

        server = srv_box["server"]
        assert set(server.gateway.online_channels.keys()) == {"chat_desktop", "im_qq", "im_qq_g90001"}
        assert server.gateway.reality_state["channel_meta"]["chat_desktop"]["scope"] == "private"

        # Remote list_profiles works over HTTP /api/profiles.
        profs = bridge.list_profiles()
        assert profs["ok"] is True and profs["current"] == "main"

        collected = []
        last_seq = 0

        def _wait_until(pred, timeout: float = 6.0) -> None:
            nonlocal last_seq
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                res = bridge.poll_events(last_seq, init["session_id"])
                collected.extend(res["events"])
                last_seq = res["last_seq"]
                if pred():
                    return
                time.sleep(0.05)
            raise AssertionError("Timed out waiting for expected multi-shell routed event")

        # 1) chat_desktop message -> replied on chat_desktop only.
        assert bridge.send_message("桌面测试")["ok"] is True
        _wait_until(lambda: any(e["role"] == "agent" and "桌面收到啦" in e["text"] for e in collected))

        # 2) im_qq private message -> replied on im_qq only, projected as inner in chat_desktop.
        srv_loop, _ = stop_evt_box["srv"]
        qq_cli = qq_box["cli"]
        asyncio.run_coroutine_threadsafe(
            qq_cli.send_sensory(
                {
                    "modality": "text",
                    "stimulus_kind": "dialog",
                    "origin": "im_qq",
                    "text": "手机测试",
                    "meta": {"platform": "qq", "channel_scope": "private", "sender_name": "主人", "sender_role": "owner"},
                },
                wait_ack=True,
            ),
            srv_loop,
        ).result(timeout=3.0)
        _wait_until(
            lambda: any(m["channel"] == "im_qq" and "QQ私聊收到啦" in m["text"] for m in qq_received)
            and any(e["role"] == "inner" and e["tag"] == "发往·im_qq" and "QQ私聊收到啦" in e["text"] for e in collected)
        )

        # 3) group message -> backend chooses cross-channel reply to chat_desktop!
        asyncio.run_coroutine_threadsafe(
            qq_cli.send_sensory(
                {
                    "modality": "text",
                    "stimulus_kind": "dialog",
                    "origin": "im_qq_g90001",
                    "text": "群里提问",
                    "meta": {"platform": "qq", "channel_scope": "group", "sender_name": "群友", "sender_role": "member", "mentioned_self": True},
                },
                wait_ack=True,
            ),
            srv_loop,
        ).result(timeout=3.0)
        _wait_until(lambda: any(e["role"] == "agent" and "群里不方便说" in e["text"] for e in collected))

        assert any(e["role"] == "user" and e["text"] == "桌面测试" for e in collected)
        assert any(e["role"] == "agent" and "桌面收到啦" in e["text"] for e in collected)
        assert any(e["role"] == "agent" and "群里不方便说" in e["text"] for e in collected)
        assert any(e["role"] == "inner" and e["tag"] == "外部·im_qq" and "手机测试" in e["text"] for e in collected)
        assert any(e["role"] == "inner" and e["tag"] == "发往·im_qq" and "QQ私聊收到啦" in e["text"] for e in collected)
        assert [m["channel"] for m in qq_received] == ["im_qq"]
        assert not any(m["channel"] == "im_qq_g90001" for m in qq_received)

        # Closing chat_desktop detaches cleanly while serve + im_qq remain online.
        runtime.stop()
        deadline2 = time.monotonic() + 2.0
        while time.monotonic() < deadline2 and "chat_desktop" in server.gateway.online_channels:
            time.sleep(0.05)
        assert "chat_desktop" not in server.gateway.online_channels
        assert set(server.gateway.online_channels.keys()) == {"im_qq", "im_qq_g90001"}
    finally:
        runtime.stop()
        if "srv" in stop_evt_box:
            srv_loop, stop_ev = stop_evt_box["srv"]
            srv_loop.call_soon_threadsafe(stop_ev.set)
        t.join(timeout=5.0)

"""Headless unit and integration tests for the standalone desktop chat window."""
from __future__ import annotations

import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, build_opener

from msub.adapters import Endpoint, LabConfig
from msub.chat import (
    BackgroundChatRuntime,
    load_chat_html,
    project_trace_for_chat,
    resolve_chat_backend,
)
from msub.core.trace import TraceRecord
from msub.profiles import ProfileManager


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
    assert "<title>MSub</title>" in html
    assert "http://" not in html and "https://" not in html
    assert "body:not(.show-inner) .inner-row" in html
    assert "e.isComposing" in html
    assert 'placeholder=""' in html
    assert '<main id="messages"></main>' in html
    for token in ("opacity-slider", "btn-passthrough", "btn-pass-exit", "footer-drag", "btn-collapse"):
        assert token in html
    for banned in ("欢迎使用", "去中心化", "无意识", "连续意识流", "连续推理流"):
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
    from msub.lab import LabServer, LabSession
    from msub.shells import GatewayShellClient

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
            session.reasoning._backend = _CrossChannelBackend()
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


def test_overlay_zones_and_bridge_controls(tmp_path: Path) -> None:
    from msub.chat import Win32OverlayController, point_in_normalized_zones

    zones = [(0.0, 0.85, 1.0, 1.0)]
    assert point_in_normalized_zones(180, 470, (0, 0), (360, 500), zones) is True
    assert point_in_normalized_zones(180, 100, (0, 0), (360, 500), zones) is False
    # Padding margin allows slight overhang near input dock edge.
    assert point_in_normalized_zones(180, 422, (0, 0), (360, 500), zones, pad_px=4) is True
    assert point_in_normalized_zones(180, 410, (0, 0), (360, 500), zones, pad_px=4) is False

    runtime = BackgroundChatRuntime(
        LabConfig(),
        backend="template",
        memory="keyword",
        data_dir=tmp_path,
        enable_lab=False,
        random_env=False,
    )
    bridge = runtime.start()
    try:
        overlay = Win32OverlayController(opacity=0.80, always_on_top=True, passthrough=False)
        bridge.set_overlay(overlay)

        init_ov = bridge.get_init()["overlay"]
        assert init_ov["opacity"] == 0.8
        assert init_ov["always_on_top"] is True
        assert init_ov["passthrough"] is False
        assert init_ov["collapsed"] is False

        assert bridge.set_opacity(0.10)["opacity"] == 0.25  # clamped floor
        assert bridge.set_opacity(1.50)["opacity"] == 1.0   # clamped ceiling
        assert bridge.set_opacity(0.68)["opacity"] == 0.68
        assert bridge.set_always_on_top(False)["always_on_top"] is False
        assert bridge.set_always_on_top(True)["always_on_top"] is True
        assert bridge.set_passthrough(True)["passthrough"] is True
        assert bridge.set_passthrough(False)["passthrough"] is False
        assert bridge.set_collapsed(True)["collapsed"] is True
        assert bridge.set_collapsed(False)["collapsed"] is False
        assert bridge.set_interactive_zones([[0.0, 0.88, 1.0, 1.0]]) == {"ok": True, "count": 1}
    finally:
        runtime.stop()


def test_win32_overlay_controller_live_hwnd() -> None:
    import sys

    if sys.platform != "win32":
        import pytest

        pytest.skip("Win32OverlayController live HWND test requires Windows")

    import ctypes
    from ctypes import wintypes
    import tkinter as tk
    from msub.chat.overlay_win32 import Win32OverlayController, resolve_root_hwnd

    GWL_EXSTYLE = -20
    WS_EX_TOPMOST = 0x00000008
    WS_EX_TRANSPARENT = 0x00000020
    SPI_GETWORKAREA = 0x0030

    class _RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    u32 = ctypes.WinDLL("user32")
    u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    u32.GetWindowLongW.restype = wintypes.LONG
    u32.GetLayeredWindowAttributes.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.COLORREF), ctypes.POINTER(wintypes.BYTE), ctypes.POINTER(wintypes.DWORD)
    ]
    u32.GetLayeredWindowAttributes.restype = wintypes.BOOL
    u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    u32.GetWindowRect.restype = wintypes.BOOL
    u32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    u32.GetClientRect.restype = wintypes.BOOL
    u32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_POINT)]
    u32.ClientToScreen.restype = wintypes.BOOL
    u32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
    u32.SystemParametersInfoW.restype = wintypes.BOOL

    root = tk.Tk()
    root.overrideredirect(True)
    root.geometry("360x500+100+100")
    root.update_idletasks()
    root.update()
    hwnd = resolve_root_hwnd(root.winfo_id())
    ctrl = Win32OverlayController(opacity=0.65, always_on_top=True, passthrough=True)
    try:
        ctrl.attach(hwnd, position_top_right=True)
        h = wintypes.HWND(hwnd)

        # 1) Top-right placement near work-area right/top.
        wa = _RECT()
        rc = _RECT()
        u32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(wa), 0)
        u32.GetWindowRect(h, ctypes.byref(rc))
        assert wa.right - rc.right < 120
        assert rc.top - wa.top < 120

        # 2) Always-on-top style set.
        ex = int(u32.GetWindowLongW(h, GWL_EXSTYLE))
        assert bool(ex & WS_EX_TOPMOST) is True

        # 3) Alpha matches 0.65 * 255.
        key = wintypes.COLORREF(0)
        alpha = wintypes.BYTE(0)
        flags = wintypes.DWORD(0)
        assert u32.GetLayeredWindowAttributes(h, ctypes.byref(key), ctypes.byref(alpha), ctypes.byref(flags))
        assert abs(int(alpha.value) - round(0.65 * 255)) <= 1

        # 4) Dynamic partial passthrough: message area transparent, input dock & Alt interactive.
        cr = _RECT()
        origin = _POINT(0, 0)
        assert u32.GetClientRect(h, ctypes.byref(cr))
        assert u32.ClientToScreen(h, ctypes.byref(origin))
        cw = cr.right - cr.left
        ch = cr.bottom - cr.top

        assert ctrl.evaluate_cursor_once((origin.x + cw // 2, origin.y + ch // 3), alt_pressed=False) is True
        assert bool(int(u32.GetWindowLongW(h, GWL_EXSTYLE)) & WS_EX_TRANSPARENT) is True

        assert ctrl.evaluate_cursor_once((origin.x + cw // 2, origin.y + int(ch * 0.92)), alt_pressed=False) is False
        assert bool(int(u32.GetWindowLongW(h, GWL_EXSTYLE)) & WS_EX_TRANSPARENT) is False

        assert ctrl.evaluate_cursor_once((origin.x + cw // 2, origin.y + ch // 3), alt_pressed=True) is False
        assert bool(int(u32.GetWindowLongW(h, GWL_EXSTYLE)) & WS_EX_TRANSPARENT) is False
    finally:
        ctrl.stop()
        root.destroy()


def test_edge_whisper_hud_live_win32(tmp_path: Path) -> None:
    import sys

    if sys.platform != "win32":
        import pytest

        pytest.skip("EdgeWhisperHUD requires Windows")

    import ctypes
    from ctypes import wintypes
    from msub.chat import EdgeWhisperHUD

    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TOPMOST = 0x00000008
    WS_EX_TRANSPARENT = 0x00000020

    u32 = ctypes.WinDLL("user32")
    u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    u32.GetWindowLongW.restype = wintypes.LONG

    runtime = BackgroundChatRuntime(
        LabConfig(),
        backend="template",
        memory="keyword",
        data_dir=tmp_path,
        enable_lab=False,
        random_env=False,
    )
    bridge = runtime.start()
    probe: dict[str, object] = {}
    try:
        bridge.send_message("测试侧缘微光")
        time.sleep(0.25)

        def _probe(hud: EdgeWhisperHUD) -> None:
            hud._items.append({"role": "agent", "text": "侧缘微光已就绪"})
            hud.render_now()
            # Ensure repeated canvas redraws never unmap the Entry widget.
            hud._redraw_dock()
            hud._redraw_dock()
            hud.root.update_idletasks()
            assert hud.stream is not None
            ex_stream = int(u32.GetWindowLongW(wintypes.HWND(hud.hwnd_stream), GWL_EXSTYLE))
            ex_dock = int(u32.GetWindowLongW(wintypes.HWND(hud.hwnd_dock), GWL_EXSTYLE))
            st_dock = int(u32.GetWindowLongW(wintypes.HWND(hud.hwnd_dock), -16))  # GWL_STYLE
            probe["stream_layered"] = bool(ex_stream & WS_EX_LAYERED)
            probe["stream_topmost"] = bool(ex_stream & WS_EX_TOPMOST)
            probe["stream_transparent"] = bool(ex_stream & WS_EX_TRANSPARENT)
            probe["dock_transparent"] = bool(ex_dock & WS_EX_TRANSPARENT)
            probe["dock_has_caption"] = bool(st_dock & 0x00C00000)  # WS_CAPTION
            probe["entry_mapped"] = bool(hud._entry.winfo_ismapped())
            hud._entry.insert(0, "你好侧缘微光")
            hud._entry.event_generate("<Return>")
            hud.root.update()
            probe["entry_after_return"] = hud._entry.get()
            probe["left_alpha"] = hud.stream.sample_alpha(4, hud.stream.h - 14)
            probe["right_alpha"] = hud.stream.sample_alpha(hud.stream.w - 14, hud.stream.h - 16)
            probe["ok"] = True

        hud = EdgeWhisperHUD(
            bridge,
            opacity=0.78,
            always_on_top=True,
            passthrough=True,
            auto_close_ms=350,
            on_ready_probe=_probe,
        )
        rc = hud.run()
        assert rc == 0
        assert probe.get("ok") is True
        assert probe["stream_layered"] is True
        assert probe["stream_topmost"] is True
        assert probe["stream_transparent"] is True
        assert probe["dock_transparent"] is False
        assert probe["dock_has_caption"] is False
        assert probe["entry_mapped"] is True
        assert probe["entry_after_return"] == ""
        assert probe["left_alpha"] == 0
        assert int(probe["right_alpha"]) > 0  # type: ignore[arg-type]
        evs = bridge.poll_events(0, "")["events"]
        assert any(ev.get("role") == "user" and ev.get("text") == "你好侧缘微光" for ev in evs)
    finally:
        runtime.stop()

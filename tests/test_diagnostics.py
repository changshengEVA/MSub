"""End-to-end tests for white-box diagnostics, baseline folding parity, CLI, HTTP API, and chat clip."""
from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import time

import pytest

from msub.__main__ import main as cli_main
from msub.adapters import LabConfig
from msub.chat import BackgroundChatRuntime
from msub.core import TraceLog, TraceRecord, UnconsciousContainer, ValveParams, VirtualClock
from msub.core.dynamics import kappa_at, presence, theta, urgency
from msub.diagnostics import (
    _build_timeline_model,
    _last_le,
    list_diagnostic_sources,
    load_trace_jsonl,
    resolve_clip_window,
    save_clip_bundle,
    slice_to_track,
    slice_trace,
    write_trace_jsonl,
)
from msub.lab import LabServer, LabSession
from msub.lab.tracks import validate_track
from msub.subsystems import (
    ActionSubsystem,
    ReasoningSubsystem,
    DriveSubsystem,
    IntentionSubsystem,
    KeywordMemoryStore,
    MemorySubsystem,
    PolicySubsystem,
    TextSensorySubsystem,
    TemplateBackend,
)


def _eval_full_model_at(records: list[TraceRecord], t_ms: int):
    dummy_clip = slice_trace(records, min(r.timestamp_ms for r in records), max(r.timestamp_ms for r in records))
    model = _build_timeline_model(dummy_clip)
    return model


def _sample_state(model: dict, default_params: ValveParams, t: int):
    pr = _last_le(model["param_hist"], t) or default_params
    envs = []
    for sig in model["signals"]:
        if t < sig["created_at"]:
            continue
        if sig["removed_at"] is not None and t >= sig["removed_at"]:
            continue
        env = _last_le(sig["versions"], t)
        if env is None:
            continue
        envs.append(env)
    env_map = {e.signal_id: e for e in envs}
    per_sig = {
        e.signal_id: (presence(e, t, env_map=env_map, p_min=pr.p_min), urgency(e, t), kappa_at(e, t))
        for e in envs
    }
    th, _ = theta(envs, t, pr)
    return th, per_sig


def test_white_box_telemetry_all_subsystems() -> None:
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    mem = MemorySubsystem(KeywordMemoryStore())
    cons = ReasoningSubsystem(TemplateBackend(pace_ms=100), startup_latency_ms=0)
    intention = IntentionSubsystem()
    policy = PolicySubsystem()
    action = ActionSubsystem()
    container = UnconsciousContainer(clock, [sensory, mem, cons, intention, policy, action])

    mem.add_memory("三苏祠在眉山市东坡区，离三苏路不远")
    mem.add_memory("明天上午十点要去图书馆借书")
    policy.add("不要在群里发言", scope_type="group", action_ban="speak")
    intention.add("把报告发给小张", cue="小张")
    clock.run_for(100)

    # 1. Dialog matching memory + cue -> triggers LLM context/complete, memory hit, intention cue.
    sensory.ingest("小张问三苏祠在眉山市哪里？", stimulus_kind="dialog", origin="chat_desktop")
    clock.run_for(5_000)

    types = {r.event_type for r in container.trace.records}
    assert "DIAG_LLM_CONTEXT" in types
    assert "DIAG_LLM_COMPLETE" in types
    assert "DIAG_MEMORY_RETRIEVAL" in types
    assert "DIAG_INTENTION_DECISION" in types

    llm_ctx = [r for r in container.trace.records if r.event_type == "DIAG_LLM_CONTEXT"]
    assert llm_ctx and isinstance(llm_ctx[0].data["messages"], list)
    assert len(llm_ctx[0].data["messages"]) >= 2

    llm_cmp = [r for r in container.trace.records if r.event_type == "DIAG_LLM_COMPLETE"]
    assert llm_cmp and llm_cmp[0].data["raw_output"]
    assert llm_cmp[0].data["emitted_clauses"] >= 1

    mem_diags = [r for r in container.trace.records if r.event_type == "DIAG_MEMORY_RETRIEVAL"]
    assert any(r.data["outcome"] == "emitted_episodic" for r in mem_diags)

    int_diags = [r for r in container.trace.records if r.event_type == "DIAG_INTENTION_DECISION"]
    assert any(r.data["action"] == "cue_triggered" for r in int_diags)

    # 2. Unrelated dialog -> memory retrieval logs miss/ineligible candidates.
    clock.advance_to(30_000)
    sensory.ingest("今天风好大呀", stimulus_kind="dialog", origin="chat_desktop")
    clock.run_for(3_000)
    mem_after = [r for r in container.trace.records if r.event_type == "DIAG_MEMORY_RETRIEVAL" and r.timestamp_ms >= 30_000]
    assert any(r.data["outcome"] in ("no_eligible_hits", "rejected_margin") for r in mem_after)

    # 3. Direct policy sync_veto when preliminary speech volition targets a group channel.
    clock.advance_to(60_000)
    cons.emit(
        __import__("msub.contracts.signals", fromlist=["SignalKind"]).SignalKind.VOLITION,
        {"text": "群里打个招呼", "channel": "im_qq_g12345"},
        p0=0.8,
        u0=0.9,
        tau_p_ms=20_000.0,
        tau_r_ms=1150.0,
        kappa=0.96,
        tau_kappa_ms=25_300.0,
    )
    clock.run_for(500)
    pol_diags = [r for r in container.trace.records if r.event_type == "DIAG_POLICY_DECISION"]
    assert any(r.data["action"] == "sync_veto" for r in pol_diags)


def test_trace_record_wall_ms_optional_backward_compat() -> None:
    log_plain = TraceLog()
    r_plain = log_plain.record("NOTE", 1000, {"message": "hi"})
    assert "wall_ms" not in r_plain.to_dict()
    assert TraceRecord.from_dict(r_plain.to_dict()).wall_ms is None

    log_wall = TraceLog(wall_clock=lambda: 1700000000123)
    r_wall = log_wall.record("NOTE", 1000, {"message": "hi"})
    d = r_wall.to_dict()
    assert d["wall_ms"] == 1700000000123
    roundtrip = TraceRecord.from_dict(d)
    assert roundtrip == r_wall


def test_baseline_folding_exact_dynamics_parity_and_bundle(tmp_path: Path) -> None:
    base_sim = 78_000_000
    wall_base = int(datetime(2026, 12, 29, 11, 0, 0).timestamp() * 1000)
    clock = VirtualClock(base_sim)
    trace = TraceLog(wall_clock=lambda: wall_base + (clock.now_ms() - base_sim))
    sensory = TextSensorySubsystem()
    mem = MemorySubsystem(KeywordMemoryStore())
    cons = ReasoningSubsystem(TemplateBackend(pace_ms=300), startup_latency_ms=0)
    intention = IntentionSubsystem()
    drive = DriveSubsystem()
    policy = PolicySubsystem()
    action = ActionSubsystem()
    container = UnconsciousContainer(
        clock,
        [sensory, mem, cons, intention, drive, policy, action],
        params=ValveParams(u_floor=0.12, beta=0.20),
        trace=trace,
    )

    drive.add("年底工作还没着落", last_fired_offset_ms=2 * 3_600_000)
    policy.add("不要在群里发言", scope_type="group", action_ban="speak")
    intention.add("整理本周会议纪要", cue="会议")
    mem.add_memory("三苏祠在眉山市东坡区")
    clock.run_for(500)

    sensory.ingest("请问三苏祠怎么走？", stimulus_kind="dialog")
    clock.advance_to(base_sim + 12_000)
    container.set_params(ValveParams(u_floor=0.18, beta=0.16))
    sensory.ingest("窗外风声", stimulus_kind="env")
    clock.advance_to(base_sim + 20_000)
    sensory.ingest("（工具返回 · clock）11:00", stimulus_kind="tool")
    clock.advance_to(base_sim + 25_000)
    sensory.ingest("（系统反馈）投递失败", stimulus_kind="system", extra_payload={"delivery_error": True})
    clock.advance_to(base_sim + 40_000)
    sensory.ingest("等等，改聊会议安排吧", stimulus_kind="dialog")
    clock.advance_to(base_sim + 55_000)
    sensory.ingest("好，会议就定在明天", stimulus_kind="dialog")
    clock.run_for(5_000)

    full_records = list(trace.records)
    t_start = base_sim + 18_000
    t_end = base_sim + 50_000

    # Verify wall-clock window resolution works cleanly.
    w_s, w_e = resolve_clip_window(
        full_records,
        wall_start_spec="11:00:18",
        wall_end_spec="11:00:50",
    )
    assert abs(w_s - t_start) <= 1000
    assert abs(w_e - t_end) <= 1000

    clip = slice_trace(full_records, t_start, t_end, session_id="parity1", profile_name="lab")
    full_model = _build_timeline_model(slice_trace(full_records, base_sim, base_sim + 60_000))
    clip_model = _build_timeline_model(clip)

    # Check 50 sample points across [t_start, t_end] for exact mathematical parity (< 1e-12).
    for i in range(50):
        tk = t_start + int((i * (t_end - t_start)) / 49)
        th_full, sigs_full = _sample_state(full_model, ValveParams(), tk)
        th_clip, sigs_clip = _sample_state(clip_model, clip.baseline_params, tk)
        assert abs(th_full - th_clip) < 1e-12, f"Theta drift at t={tk}: {th_full} vs {th_clip}"
        for sid, (pf, uf, kf) in sigs_full.items():
            if max(pf, uf, kf) <= 1e-5:
                continue
            assert sid in sigs_clip, f"Missing live signal {sid} at t={tk}"
            pc, uc, kc = sigs_clip[sid]
            assert abs(pf - pc) < 1e-12
            assert abs(uf - uc) < 1e-12
            assert abs(kf - kc) < 1e-12

    # Save full diagnostic bundle & validate every output artifact.
    out_dir = tmp_path / "bundle"
    manifest = save_clip_bundle(
        full_records,
        out_dir,
        start_ms=t_start,
        end_ms=t_end,
        session_id="parity1",
        profile_name="lab",
    )
    assert manifest["record_count"] == len(clip.records)
    assert (out_dir / "clip.jsonl").is_file()
    svg_text = (out_dir / "dynamics.svg").read_text(encoding="utf-8")
    assert svg_text.startswith("<svg") and "<polyline" in svg_text and "泳道" in svg_text

    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "![动力学与行为时序图](dynamics.svg)" in md_text
    assert "LLM 实际输入 Prompt" in md_text
    assert "自动发现的问题与改进线索" in md_text

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "<svg" in html_text
    # Zero external resource links (the only URL text may be escaped prompt content inside <pre>).
    import re as _re
    assert not _re.search(r'(?:src|href)\s*=\s*["\']https?://', html_text, _re.IGNORECASE)
    assert 'xmlns="http://' not in html_text

    track_data = json.loads((out_dir / "repro_track.json").read_text(encoding="utf-8"))
    _, errors = validate_track(track_data)
    assert errors == []
    # Tool and system internal feedback must be excluded from repro_track.json.
    for ev in track_data["events"]:
        assert "工具返回" not in ev.get("text", "")
        assert "系统反馈" not in ev.get("text", "")
    assert track_data["settings"]["params"]["u_floor"] == pytest.approx(0.18)

    # Re-loading clip.jsonl preserves exact records.
    reloaded = load_trace_jsonl(out_dir / "clip.jsonl")
    assert len(reloaded) == len(clip.records)


def test_cli_trace_list_and_clip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_root = tmp_path / "data"
    env_dir = data_root / "envs" / "main"
    sdir = env_dir / "sessions"
    sdir.mkdir(parents=True)

    base_sim = 78_000_000
    wall_base = int(datetime(2026, 12, 29, 10, 0, 0).timestamp() * 1000)
    recs = [
        TraceRecord(1, "NOTE", base_sim, {"message": "实验台启动（session=abc123） · 档位=main"}, wall_ms=wall_base),
        TraceRecord(
            2,
            "SIGNAL_EMITTED",
            base_sim + 10_000,
            {
                "signal_id": "sensory_text:1",
                "source": "sensory_text",
                "kind": "sensory_onset",
                "onset_ms": base_sim + 10_000,
                "p0": 0.9,
                "u0": 0.85,
                "tau_p_ms": 6000.0,
                "tau_r_ms": 1000.0,
                "kappa": 0.0,
                "tau_kappa_ms": None,
                "stage_onset_ms": base_sim + 10_000,
                "fired_count": 1,
                "last_fired_ms": base_sim + 10_000,
                "payload": {"text": "早安", "channel": "dialog"},
            },
            wall_ms=wall_base + 10_000,
        ),
        TraceRecord(
            3,
            "IGNITION_BROADCAST",
            base_sim + 10_000,
            {
                "broadcast_id": 1,
                "focus_id": "sensory_text:1",
                "focus_source": "sensory_text",
                "focus_kind": "sensory_onset",
                "u": 0.85,
                "theta": 0.12,
                "stage_p_sum": 0.9,
                "stage_ids": ["sensory_text:1"],
                "candidates_digest": [],
                "focus_text": "早安",
            },
            wall_ms=wall_base + 10_000,
        ),
    ]
    write_trace_jsonl(recs, sdir / "abc123.jsonl")

    assert cli_main(["trace", "list", "--data-root", str(data_root)]) == 0
    out_ls = capsys.readouterr().out
    assert "abc123" in out_ls

    out_clip = tmp_path / "cli_clip"
    assert (
        cli_main(
            [
                "clip",
                "--data-root",
                str(data_root),
                "--last",
                "2m",
                "--save-track",
                "repro-morning",
                "-o",
                str(out_clip),
            ]
        )
        == 0
    )
    out_msg = capsys.readouterr().out
    assert "repro-morning" in out_msg
    assert (out_clip / "report.html").is_file()
    assert (out_clip / "dynamics.svg").is_file()
    assert (env_dir / "tracks" / "repro-morning.json").is_file()

    # Wall-clock clip via trace clip
    out_wall = tmp_path / "wall_clip"
    assert (
        cli_main(
            [
                "trace",
                "clip",
                "--data-root",
                str(data_root),
                "--wall-from",
                "10:00:05",
                "--wall-to",
                "10:00:15",
                "-o",
                str(out_wall),
            ]
        )
        == 0
    )
    assert (out_wall / "clip.jsonl").is_file()


async def _http_req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else b""
    headers = [
        f"{method} {path} HTTP/1.1",
        "Host: 127.0.0.1",
        "Connection: close",
    ]
    if body is not None:
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(data)}")
    req = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + data
    writer.write(req)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    await writer.wait_closed()
    head, _, resp_body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ")[1])
    hdrs = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return status, hdrs, resp_body


def test_lab_server_diagnostic_endpoints_and_chat_bridge(tmp_path: Path) -> None:
    async def _run() -> None:
        session = await LabSession.create(LabConfig(), backend="template", memory="keyword", data_dir=tmp_path)
        server = LabServer(session, host="127.0.0.1", port=0)
        await server.start()
        port = server.bound_port
        try:
            # Trigger a dialog turn so trace has real events and wall_ms.
            res = session.handle_command({"cmd": "dialog", "text": "你好，请问现在几点？"})
            assert res["ok"] is True
            await asyncio.sleep(0.8)

            # 1. List sources
            st, _, b = await _http_req(port, "GET", "/api/diagnostics/sources")
            assert st == 200
            sources = json.loads(b.decode("utf-8"))
            assert sources["ok"] is True
            sid = sources["current_session_id"]
            assert any(s["id"] == sid for s in sources["sessions"])

            # 2. Fetch source records
            st, _, b = await _http_req(port, "GET", f"/api/diagnostics/source?kind=session&id={sid}")
            assert st == 200
            src_payload = json.loads(b.decode("utf-8"))
            assert src_payload["ok"] is True and len(src_payload["records"]) > 0
            assert any(r.get("wall_ms") is not None for r in src_payload["records"])

            # 3. Create clip
            st, _, b = await _http_req(port, "POST", "/api/diagnostics/clip", {"last_ms": 60_000, "save": True})
            assert st == 200
            clip_res = json.loads(b.decode("utf-8"))
            assert clip_res["ok"] is True
            cid = clip_res["clip_id"]

            # 4. Serve clip HTML & SVG
            st, hdrs, html_bytes = await _http_req(port, "GET", f"/api/clips/{cid}/report.html")
            assert st == 200 and "text/html" in hdrs.get("content-type", "")
            assert b"<svg" in html_bytes
            st, hdrs, svg_bytes = await _http_req(port, "GET", f"/api/clips/{cid}/dynamics.svg")
            assert st == 200 and "image/svg+xml" in hdrs.get("content-type", "")
            assert svg_bytes.startswith(b"<svg")

            # 5. Slice to track
            st, _, b = await _http_req(port, "POST", "/api/diagnostics/to_track", {"track_id": "diag-track"})
            assert st == 200
            trk_res = json.loads(b.decode("utf-8"))
            assert trk_res["ok"] is True and trk_res["id"] == "diag-track"
            assert (tmp_path / "tracks" / "diag-track.json").is_file()

            # 6. Confirm path traversal rejected
            st, _, _ = await _http_req(port, "GET", "/api/clips/../secret/report.html")
            assert st in (400, 403, 404)
        finally:
            await server.close()

    asyncio.run(_run())

    # 7. DesktopChatBridge.capture_clip (hosted mode)
    chat_dir = tmp_path / "chat_data"
    runtime = BackgroundChatRuntime(
        LabConfig(),
        backend="template",
        memory="keyword",
        data_dir=chat_dir,
        enable_lab=False,
        random_env=False,
    )
    bridge = runtime.start()
    try:
        bridge.send_message("测试截取")
        time.sleep(0.3)
        res = bridge.capture_clip(60_000, open_report=False)
        assert res["ok"] is True
        assert Path(res["report_html"]).is_file()
        assert list_diagnostic_sources(chat_dir)["clips"]
    finally:
        runtime.stop()

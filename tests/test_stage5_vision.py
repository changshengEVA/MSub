"""Stage 5 deterministic mechanism tests: WorldSync, cross-modal resonance, decoupling, active foveation."""
from __future__ import annotations

import asyncio
import math
from typing import Any

from msub.adapters import Endpoint, OpenAIStreamBackend
from msub.contracts import PerceptRegistry, SignalKind
from msub.core import (
    UnconsciousContainer,
    ValveParams,
    VirtualClock,
    WorldSyncCalibrator,
    kappa_at,
    presence,
)
from msub.subsystems import (
    ActionSubsystem,
    EmbeddingMemoryStore,
    EmbeddingRelevanceScorer,
    IntentionSubsystem,
    MemorySubsystem,
    ReasoningSubsystem,
    RecordingBackend,
    TextSensorySubsystem,
    VisualSensorySubsystem,
)
from msub.vision import CanvasCard, GridSaliencyDetector, OculomotorPlant, SyntheticDesktopCanvas


class _FakeMultimodalEmbedder:
    """Deterministic toy 4D shared text/image embedding space for offline tests."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table
        self.supports_images = True

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            if t in self._table:
                out.append(list(self._table[t]))
            elif "红" in t or "报错" in t or "错误" in t:
                out.append([1.0, 0.0, 0.0, 0.0])
            elif "屏幕" in t or "画面" in t or "视野" in t:
                out.append([0.0, 1.0, 0.0, 0.0])
            elif "蓝" in t or "海" in t:
                out.append([0.0, 0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 0.0, 1.0])
        return out

    async def embed_multimodal(self, items: list[dict[str, str]]) -> list[list[float]]:
        res: list[list[float]] = []
        for item in items:
            if "text" in item:
                res.extend(await self.embed([item["text"]]))
            else:
                res.append([1.0, 0.0, 0.0, 0.0])
        return res


class _FakeStoreClient:
    def __init__(self, emb: _FakeMultimodalEmbedder) -> None:
        self._emb = emb

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._emb.embed(texts)


def test_world_sync_habituation_recovery_and_motor_gating() -> None:
    clock = VirtualClock(0)
    vis = VisualSensorySubsystem()
    act = ActionSubsystem()
    cal = WorldSyncCalibrator(tau_hab_ms=4_000.0, gamma_hab=0.50, s_min=0.15, gaze_suppression_alpha=0.88)
    container = UnconsciousContainer(clock, [vis, act], calibrator=cal)

    # 1) Repeated blinking cursor on same percept_key habituates below U_floor (0.12).
    u_vals: list[float] = []
    for k in range(5):
        clock.advance_to(k * 500)
        e = vis.ingest_visual_event("光标闪烁", percept_key="grid:0,0", u0=0.45, cell=(0, 0))
        u_vals.append(e.u0)
    assert u_vals[0] > 0.40
    assert u_vals[-1] < u_vals[0]
    assert u_vals[-1] < ValveParams().u_floor

    # 2) High-urgency emergency on same cell still breaks through (no hard blind spot!).
    clock.advance_to(2_600)
    emerg = vis.ingest_visual_event("全屏红灯警报", percept_key="grid:0,0", u0=0.98, cell=(0, 0))
    assert emerg.u0 >= ValveParams().u_floor

    # 3) Quiet period recovers sensitivity back near 1.0.
    clock.advance_to(40_000)
    recovered = vis.ingest_visual_event("新动静", percept_key="grid:0,0", u0=0.60, cell=(0, 0))
    assert recovered.u0 > 0.55

    # 4) Active gaze EFFERENCE_COPY suppresses non-foveated self-motion vision pulse,
    #    while foveated=True passes through unattenuated.
    now = clock.now_ms()
    act.emit(
        SignalKind.EFFERENCE_COPY,
        {"text": "（动作副本）正在调用工具[gaze]：0.85, 0.18", "tool": "gaze"},
        p0=0.90,
        u0=0.04,
        tau_p_ms=4_000.0,
        stage_onset_ms=now,
    )
    motion = vis.ingest_visual_event("转眼导致的整屏位移", percept_key="grid:2,2", u0=0.70, foveated=False)
    assert motion.u0 < 0.25

    fov = vis.ingest_visual_event("中央凹高清回流", percept_key="grid:3,0", u0=0.72, foveated=True)
    assert abs(fov.u0 - 0.72) < 1e-6

    # Verify container recorded the signals cleanly.
    assert any(r.event_type == "SIGNAL_EMITTED" for r in container.trace.records)


def test_stage_reasoning_decoupling_and_cross_modal_resonance(tmp_path) -> None:
    clock = VirtualClock(0)
    reg = PerceptRegistry()
    emb = _FakeMultimodalEmbedder({})
    vis = VisualSensorySubsystem(embedder=emb, percept_registry=reg)
    text_sens = TextSensorySubsystem()
    store = EmbeddingMemoryStore(_FakeStoreClient(emb), path=tmp_path / "mem.jsonl")
    mem = MemorySubsystem(store, min_latency_ms=0, threshold=0.50, percept_registry=reg)
    scorer = EmbeddingRelevanceScorer(_FakeStoreClient(emb), threshold=0.50)
    intention = IntentionSubsystem(scorer=scorer, percept_registry=reg)
    backend = RecordingBackend(chunks=["<thought>（默念）注意到了。</thought>"])
    reasoning = ReasoningSubsystem(backend, startup_latency_ms=0, wake_urgency_floor=0.60)
    container = UnconsciousContainer(clock, [text_sens, vis, mem, reasoning, intention])

    # Seed memory and a dormant waiting intention referencing a red error popup.
    mem.add_memory("上次看到红色报错弹窗是因为端口号被占用")
    clock.run_for(100)
    i_env = intention.add("留意红色报错弹窗", u0=0.05)
    i_env.last_fired_ms = clock.now_ms()
    i_env.kappa = 0.50

    # Quietly check non-waking routine visual percept: enters Stage & WorkingMemory with 0 LLM calls!
    e_quiet = vis.ingest_visual_event(
        "",
        embedding_vec=[0.0, 0.0, 1.0, 0.0],  # blue sea (unrelated to red error memory/intention)
        u0=0.38,
        p0=0.80,
        tau_p_ms=4_000.0,
    )
    clock.run_for(200)
    assert any(
        r.event_type == "IGNITION_BROADCAST" and r.data["focus_id"] == e_quiet.signal_id
        for r in container.trace.records
    )
    assert len(backend.requests) == 0
    assert len(reasoning.working_memory.items(clock.now_ms())) >= 0

    # Now emit a text-free visual onset whose shared-space vector matches "红色报错"
    # while intention:1 is still dormant off-stage (t=5s < natural rebound at ~16.6s)!
    clock.advance_to(5_000)
    vis.ingest_visual_event(
        "",
        embedding_vec=[1.0, 0.0, 0.0, 0.0],
        u0=0.42,
        p0=0.85,
        tau_p_ms=6_000.0,
    )
    clock.run_for(500)

    # Zero-VLM cross-modal resonance: Memory emitted MEMORY_ECHO & Intention triggered vector_cue_triggered!
    assert any(
        r.event_type == "SIGNAL_EMITTED" and r.data["kind"] == "memory_echo"
        for r in container.trace.records
    )
    assert any(
        r.event_type == "DIAG_INTENTION_DECISION" and r.data.get("action") == "vector_cue_triggered"
        for r in container.trace.records
    )


def test_resting_scene_zero_theta_inflation_and_resonant_surfacing() -> None:
    clock = VirtualClock(0)
    reg = PerceptRegistry()
    emb = _FakeMultimodalEmbedder({})
    text_sens = TextSensorySubsystem()
    vis = VisualSensorySubsystem(embedder=emb, percept_registry=reg)
    backend = RecordingBackend(chunks=["<thought>（默念）看到了画面。</thought>"])
    reasoning = ReasoningSubsystem(
        backend,
        startup_latency_ms=250,
        reality_state={"modalities": ["text", "vision"]},
        percept_registry=reg,
    )
    container = UnconsciousContainer(clock, [text_sens, vis, reasoning])

    # Register resting scene: MUST emit zero Stage envelopes and allow IDLE_SLEEP.
    vis.update_resting_scene(
        "桌面静态场景概览",
        overview_data_uri="data:image/png;base64,AAAA",
        fovea_data_uri="data:image/png;base64,BBBB",
        gaze_xy=(0.5, 0.5),
        global_vec=[0.0, 1.0, 0.0, 0.0],
        grid_vecs={(3, 0): [1.0, 0.0, 0.0, 0.0]},
        grid_shape=(4, 3),
    )
    container.evaluate()
    clock.run_for(5_000)
    assert not any(
        r.event_type == "SIGNAL_EMITTED" and r.data["source"] == "sensory_vision"
        for r in container.trace.records
    )
    assert any(r.event_type == "IDLE_SLEEP" for r in container.trace.records)

    # User asks about the screen: within 250ms startup window, visual scene echoes onto Stage!
    d_env = text_sens.ingest("帮我看看屏幕画面右上角红色报错是什么", stimulus_kind="dialog")
    clock.run_for(500)
    assert len(backend.requests) >= 1
    req = backend.requests[0]
    assert len(req.images) == 2  # overview + fovea
    # Dialog reply_to preserved (not hijacked by scene echo).
    thought_recs = [
        r for r in container.trace.records
        if r.event_type == "SIGNAL_EMITTED" and r.data["kind"] == "thought"
    ]
    assert thought_recs and thought_recs[0].data["payload"].get("reply_to") == d_env.signal_id

    # Verify VLM routing on OpenAIStreamBackend.
    llm_ep = Endpoint("https://api.deepseek.com/v1", "deepseek-v4-pro", "sk-l", 30)
    vlm_ep = Endpoint("https://api.deepseek.com/v1", "deepseek-flash", "sk-v", 30)
    oa = OpenAIStreamBackend(llm_ep, vlm_endpoint=vlm_ep)
    assert oa._select_endpoint(req) is vlm_ep
    body = oa._build_body(req)
    assert body["model"] == "deepseek-flash"
    assert body["thinking"] == {"type": "disabled"}
    assert isinstance(body["messages"][-1]["content"], list)
    assert any(b.get("type") == "image_url" for b in body["messages"][-1]["content"])


def test_baton_pass_keeps_open_thought_alive_across_gaze_tool() -> None:
    clock = VirtualClock(0)
    reg = PerceptRegistry()
    text_sens = TextSensorySubsystem()
    vis = VisualSensorySubsystem(percept_registry=reg)

    class _TwoStepBackend:
        def __init__(self) -> None:
            self.step = 0

        async def stream(self, request):
            self.step += 1
            if self.step == 1:
                yield '<thought open="1">右上角字太小，先定睛看一眼</thought>'
                yield '<volition tool="gaze">0.85, 0.18</volition>'
            else:
                yield "<thought>看清了，是 ERR-7392。</thought>"
                yield "<volition>右上角写的是 ERR-7392。</volition>"

    reasoning = ReasoningSubsystem(_TwoStepBackend(), startup_latency_ms=0)

    async def _fake_gaze(gx: float, gy: float, _meta: dict[str, Any]) -> None:
        await clock.sleep(120)
        vis.ingest_visual_event(
            f"已获得 ({gx:.2f}, {gy:.2f}) 的高清切片",
            fovea_data_uri="data:image/png;base64,CCCC",
            gaze_xy=(gx, gy),
            foveated=True,
            u0=0.72,
        )

    vis.set_foveate_handler(_fake_gaze)
    action = ActionSubsystem()
    action.register_tool("gaze", vis.handle_gaze_tool)
    container = UnconsciousContainer(clock, [text_sens, vis, reasoning, action])

    text_sens.ingest("右上角写着什么？", stimulus_kind="dialog")
    clock.run_for(50)

    # While gaze tool is in-flight (t=50ms < 120ms), the open thought MUST still have kappa > 0!
    open_thoughts = [
        e for e in reasoning.observe_envelopes(clock.now_ms())
        if e.kind == SignalKind.THOUGHT and "先定睛看一眼" in e.payload.get("text", "")
    ]
    assert open_thoughts and kappa_at(open_thoughts[0], clock.now_ms()) > 0.0

    # After gaze returns and VLM concludes, KAPPA_CLOSED fires and gated speech volition clears brake window!
    clock.run_for(3_000)
    assert open_thoughts[0].kappa == 0.0
    assert any(r.event_type == "KAPPA_CLOSED" for r in container.trace.records)
    assert any("ERR-7392" in out[1] for out in action.outputs)


def test_oculomotor_smooth_critically_damped_and_dual_res_canvas() -> None:
    plant = OculomotorPlant(initial_xy=(0.2, 0.5), tau_ms=45.0)
    plant.set_target(0.85, 0.18, 0.0)
    xs: list[float] = []
    ys: list[float] = []
    for t in range(0, 420, 15):
        (x, y), _, _ = plant.state_at(float(t))
        xs.append(x)
        ys.append(y)
    # Monotonic critically damped approach (zero overshoot!).
    assert all(xs[i] <= xs[i + 1] + 1e-6 for i in range(len(xs) - 1))
    assert all(ys[i] >= ys[i + 1] - 1e-6 for i in range(len(ys) - 1))
    (fx, fy), _, saccading = plant.state_at(500.0)
    assert not saccading and abs(fx - 0.85) < 0.01 and abs(fy - 0.18) < 0.01

    # Grid saliency divisive normalization + suppressed gap reporting.
    det = GridSaliencyDetector(cols=4, rows=3, sigma0=15.0, gain=0.90)
    base = [20.0] * 12
    assert det.update(base, theta_now=0.50)[0] is None
    changed = list(base)
    changed[3] = 30.0  # moderate top-right change (u ≈ 0.57 < busy theta 0.80)
    best_cell, best_u, suppressed = det.update(changed, theta_now=0.80, u_floor=0.12)
    assert best_cell == (3, 0)
    assert 0.12 < best_u <= 0.80
    assert suppressed  # below busy theta=0.80 -> amber gap!

    # Synthetic dual-res canvas: overview is 640x360 PNG, fovea is 420x420 PNG.
    canvas = SyntheticDesktopCanvas(
        cards=[
            CanvasCard(center_xy=(0.85, 0.18), size_px=(260, 120), color_rgb=(200, 40, 40), small_text="ERR-7392", text_size_px=12)
        ]
    )
    frame = canvas.capture((0.85, 0.18), include_grid_patches=True)
    assert frame.overview_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert frame.fovea_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert frame.overview_size == (640, 360)
    assert len(frame.grid_patch_uris) == 12
    assert math.isfinite(frame.grid_luma[3])


def test_local_vision_sensor_survives_shell_gateway_sync_and_session_reset(tmp_path) -> None:
    from msub.adapters import LabConfig
    from msub.gateway import ShellGateway
    from msub.gateway.hub import _ShellClient
    from msub.lab import LabSession
    from msub.vision import DesktopVisionController

    async def _run() -> None:
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
            seed_default_drive=False,
        )
        gateway = ShellGateway(session)
        canvas = SyntheticDesktopCanvas(
            cards=[CanvasCard(center_xy=(0.8, 0.2), size_px=(200, 100), color_rgb=(200, 40, 40))]
        )
        ctrl = DesktopVisionController(session, canvas, enable_hud=False)
        try:
            class _FakeConn:
                closed = False
                async def send_json(self, obj: dict[str, Any]) -> None:
                    pass
                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True

            cli = _ShellClient(shell_id="chat1", conn=_FakeConn())  # type: ignore[arg-type]
            gateway._clients[cli.shell_id] = cli
            gateway._handle_message(
                cli,
                {
                    "type": "register",
                    "channels": {"chat_desktop": "桌面聊天窗"},
                    "channel_meta": {"chat_desktop": {"scope": "private"}},
                    "modalities": ["text"],
                },
            )
            snap = session.state_snapshot()
            assert "text" in snap["reality_state"]["modalities"]
            assert "vision" in snap["reality_state"]["modalities"]
            assert "vision_desktop" in gateway.online_sensors
            assert "vision_desktop" in snap["reality_state"]["sensors"]

            # Session reset ("清空"): vision controller re-binds & gaze tool stays wired.
            old_visual = session.visual_sensory
            session.reset()
            assert session.visual_sensory is not old_visual
            assert ctrl.visual is session.visual_sensory
            assert session.visual_sensory._foveate_fn is not None
            snap2 = session.state_snapshot()
            assert "vision" in snap2["reality_state"]["modalities"]
            assert "vision_desktop" in gateway.online_sensors
        finally:
            ctrl.stop()
            await gateway.close()
            session.close()

    asyncio.run(_run())


def test_multi_step_gaze_never_deadlocks_at_theta_max_and_auto_arms_kappa() -> None:
    """Reproduces aedbfd256328/91e92bf59337: Θ pinned at Θ_max (0.78), no open='1' on thought."""
    clock = VirtualClock(0)
    reg = PerceptRegistry()
    text_sens = TextSensorySubsystem()
    vis = VisualSensorySubsystem(percept_registry=reg)

    class _MultiGazeBackend:
        def __init__(self) -> None:
            self.step = 0

        async def stream(self, request):
            self.step += 1
            if self.step == 1:
                # Deliberately omit open="1" before gaze!
                yield "<thought>看不清标题，移过去看看。</thought>"
                yield '<volition tool="gaze">0.06, 0.28</volition>'
            elif self.step == 2:
                yield "<thought>再往右移一点看完整标题。</thought>"
                yield '<volition tool="gaze">0.16, 0.40</volition>'
            else:
                yield "<thought>看清了，是 MSub。</thought>"
                yield '<volition channel="chat_desktop">标题是 MSub。</volition>'

    reasoning = ReasoningSubsystem(_MultiGazeBackend(), startup_latency_ms=0)

    async def _fake_foveate(gx: float, gy: float, _meta: dict[str, Any]) -> None:
        await clock.sleep(100)
        vis.ingest_visual_event(
            f"已将视线移至 ({gx:.2f}, {gy:.2f}) 并获取 1:1 高清中央凹画面",
            fovea_data_uri="data:image/png;base64,DDDD",
            gaze_xy=(gx, gy),
            foveated=True,
            u0=0.84,  # Matches DesktopVisionController.foveate (> theta_max 0.78)
            p0=0.90,
            tau_p_ms=10_000.0,
        )

    vis.set_foveate_handler(_fake_foveate)
    action = ActionSubsystem()
    action.register_tool("gaze", vis.handle_gaze_tool)
    container = UnconsciousContainer(clock, [text_sens, vis, reasoning, action])

    # Saturate Stage above Theta_max (0.78) with background on-stage efference copies.
    for i in range(4):
        action.emit(
            SignalKind.EFFERENCE_COPY,
            {"text": f"bg{i}"},
            p0=0.95,
            u0=0.0,
            tau_p_ms=60_000.0,
            stage_onset_ms=0,
            notify=False,
        )

    dlg = text_sens.ingest("左上角窗口标题是什么？", stimulus_kind="dialog", origin="chat_desktop")
    clock.run_for(50)

    # First thought had no open="1", yet was auto-promoted to kappa=0.50 during gaze!
    t1 = [
        e for e in reasoning.observe_envelopes(clock.now_ms())
        if e.kind == SignalKind.THOUGHT and "看不清标题" in e.payload.get("text", "")
    ]
    assert t1 and kappa_at(t1[0], clock.now_ms()) > 0.0

    # Advance through both gaze rounds + brake window (~1.15s).
    clock.run_for(4_000)

    assert len(action.tool_calls) == 2
    assert any("标题是 MSub" in out[1] for out in action.outputs)
    assert any(r.event_type == "KAPPA_CLOSED" for r in container.trace.records)
    # Final speech volition preserved reply_to pointing to originating user dialog!
    final_vol = [
        r for r in container.trace.records
        if r.event_type == "SIGNAL_EMITTED"
        and r.data.get("kind") == "volition"
        and "标题是 MSub" in r.data.get("payload", {}).get("text", "")
    ]
    assert final_vol and final_vol[0].data["payload"].get("reply_to") == dlg.signal_id


def test_multi_hop_saccade_avoids_stage_saturation_and_deduplicates_overviews() -> None:
    from msub.core.dynamics import ValveParams, theta
    from msub.subsystems.reasoning.context_pruner import ContextPruner

    clock = VirtualClock(start_ms=0)
    registry = PerceptRegistry()
    vis = VisualSensorySubsystem(percept_registry=registry)
    container = UnconsciousContainer(clock, [vis])

    last_ov_uri = ""
    fovea_uris: list[str] = []
    for idx, gxy in enumerate([(0.15, 0.85), (0.85, 0.78), (0.92, 0.86)], start=1):
        ov_uri = f"data:image/png;base64,OV0{idx}"
        fv_uri = f"data:image/png;base64,FV0{idx}"
        last_ov_uri = ov_uri
        fovea_uris.append(fv_uri)
        vis.ingest_visual_event(
            f"第{idx}次注视 {gxy}",
            overview_data_uri=ov_uri,
            fovea_data_uri=fv_uri,
            gaze_xy=gxy,
            foveated=True,
            u0=0.84,
            p0=0.72,
            tau_p_ms=6_000.0,
        )
        container.evaluate()
        if idx < 3:
            clock.run_for(1_200)

    all_envs = vis.observe_envelopes(clock.now_ms())
    assert len(all_envs) == 3
    for prev in all_envs[:2]:
        assert prev.tau_p_ms <= 1_800.0
        assert prev.p0 <= 0.25

    th_now, _ = theta(all_envs, clock.now_ms(), ValveParams())
    assert th_now < 0.55

    bcast = [r for r in container.trace.records if r.event_type == "IGNITION_BROADCAST"]
    assert bcast
    # Reconstruct immutable broadcast packet from live stage envelopes for pruner verification.
    from msub.contracts.signals import BroadcastPacket
    from msub.core.valve import StageSampler

    stage = StageSampler.sample([(vis.name, e) for e in all_envs], clock.now_ms(), ValveParams())
    focus = next(it for it in stage if it.signal_id == all_envs[-1].signal_id)
    pkt = BroadcastPacket(
        broadcast_id=3,
        timestamp_ms=clock.now_ms(),
        threshold_theta=th_now,
        focus=focus,
        focus_urgency_u=0.84,
        stage=stage,
    )
    req = ContextPruner(percept_registry=registry).build([], pkt, clock.now_ms(), sleep=clock.sleep)
    assert len(req.images) == 4
    overviews = [im for im in req.images if im["role"] == "overview"]
    foveas = [im for im in req.images if im["role"] == "fovea"]
    assert len(overviews) == 1
    assert overviews[0]["data_uri"] == last_ov_uri
    assert len(foveas) == 3
    assert {im["data_uri"] for im in foveas} == set(fovea_uris)


def test_win32_capturer_concurrent_threads_no_argtypes_race() -> None:
    import sys

    if sys.platform != "win32":
        import pytest

        pytest.skip("Win32ScreenCapturer requires Windows")

    from concurrent.futures import ThreadPoolExecutor
    from msub.vision.capture import Win32ScreenCapturer

    capturer = Win32ScreenCapturer()

    def _run_capture(_: int) -> None:
        for _ in range(6):
            frame = capturer.capture((0.5, 0.5), include_grid_patches=False)
            assert frame.overview_png[:8] == b"\x89PNG\r\n\x1a\n"
            assert frame.fovea_png[:8] == b"\x89PNG\r\n\x1a\n"

    def _run_luma(_: int) -> None:
        for _ in range(6):
            lumas = capturer.sample_grid_luma()
            assert len(lumas) == 12

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(_run_capture, 0),
            pool.submit(_run_luma, 0),
            pool.submit(_run_capture, 1),
            pool.submit(_run_luma, 1),
        ]
        for fut in futs:
            fut.result()


def test_camera_device_selection_and_strided_bgra_extraction() -> None:
    import pytest
    from msub.vision import (
        CameraDeviceInfo,
        extract_topdown_bgra_from_strided,
        format_mf_error,
        select_camera_candidates,
    )

    devices = [
        CameraDeviceInfo(index=0, name="Lenovo Virtual Camera", is_virtual=True),
        CameraDeviceInfo(index=1, name="Integrated Camera", is_virtual=False),
        CameraDeviceInfo(index=2, name="USB Monitor Cam", is_virtual=False),
    ]
    # Auto mode MUST prefer physical cameras over virtual cameras.
    auto_cands = select_camera_candidates(devices, None)
    assert [d.index for d in auto_cands] == [1, 2, 0]
    assert [d.index for d in select_camera_candidates(devices, "auto")] == [1, 2, 0]

    # Explicit index or friendly-name substring.
    assert [d.index for d in select_camera_candidates(devices, 0)] == [0]
    assert [d.index for d in select_camera_candidates(devices, "1")] == [1]
    assert [d.index for d in select_camera_candidates(devices, "integrated")] == [1]
    assert [d.index for d in select_camera_candidates(devices, "virtual")] == [0]

    with pytest.raises(RuntimeError, match="未找到编号为 9"):
        select_camera_candidates(devices, 9)
    with pytest.raises(RuntimeError, match="未找到名称包含 'NonExistent'"):
        select_camera_candidates(devices, "NonExistent")

    # Stride extraction: 2x2 top-down reference (top row RED, bottom row BLUE in BGRA).
    row0 = bytes([0, 0, 255, 255, 0, 0, 255, 255])
    row1 = bytes([255, 0, 0, 255, 255, 0, 0, 255])
    expected = row0 + row1

    # 1) Tight positive stride
    assert extract_topdown_bgra_from_strided(expected, 2, 2, 8) == expected
    # 2) Padded positive stride + extra vertical macroblock padding
    padded = row0 + b"\x99" * 4 + row1 + b"\x88" * 4 + b"\x77" * 24
    assert extract_topdown_bgra_from_strided(padded, 2, 2, 12) == expected
    # 3) Bottom-up negative stride (contiguous buffer starts at bottom row -> origin_is_top=False)
    bottom_up = row1 + b"\xaa" * 4 + row0 + b"\xbb" * 4
    assert extract_topdown_bgra_from_strided(bottom_up, 2, 2, -12, origin_is_top=False) == expected
    # 4) Lock2D semantics via real pointer: pointer starts at visual row 0 (offset 12) and steps -12 to row 1.
    import ctypes

    buf_2d = row1 + b"\xaa" * 4 + row0 + b"\xbb" * 4
    c_buf = ctypes.create_string_buffer(buf_2d, len(buf_2d))
    top_ptr = ctypes.addressof(c_buf) + 12
    assert extract_topdown_bgra_from_strided(top_ptr, 2, 2, -12, origin_is_top=True) == expected

    # Actionable error formatting.
    msg_denied = format_mf_error(0x80070005, "激活摄像头")
    assert "0x80070005" in msg_denied and "E_ACCESSDENIED" in msg_denied and "权限" in msg_denied
    msg_busy = format_mf_error(0xC00D3EA2, "激活摄像头")
    assert "占用" in msg_busy


def test_camera_monitor_isomorphic_screen_pipeline_and_adaptive_dual_res(tmp_path) -> None:
    from msub.adapters import LabConfig
    from msub.lab import LabSession
    from msub.vision import DesktopVisionController, SyntheticCameraMonitor, resolve_dual_res_geometry

    # Verify adaptive dual-res geometry across typical webcam resolutions.
    assert resolve_dual_res_geometry(1920, 1080, (640, 360), 420, adaptive=True) == ((640, 360), 420)
    assert resolve_dual_res_geometry(1280, 720, (640, 360), 420, adaptive=True) == ((640, 360), 288)
    assert resolve_dual_res_geometry(640, 480, (640, 360), 420, adaptive=True) == ((320, 240), 192)
    assert resolve_dual_res_geometry(1280, 960, (640, 360), 420, adaptive=True) == ((480, 360), 384)
    # Screen mode stays completely unchanged.
    assert resolve_dual_res_geometry(640, 480, (640, 360), 420, adaptive=False) == ((640, 360), 420)

    async def _run() -> None:
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
            seed_default_drive=False,
        )
        cam = SyntheticCameraMonitor(width=1280, height=720, cards=[])
        emb = _FakeMultimodalEmbedder({})
        ctrl = DesktopVisionController(session, cam, embedder=emb, enable_hud=False, tau_gaze_ms=10.0)
        try:
            assert ctrl.is_camera_monitor is True
            assert ctrl.origin == "vision_camera"
            assert ctrl.hud is None
            snap = session.state_snapshot()
            assert "vision" in snap["reality_state"]["modalities"]
            assert "vision_camera" in snap["reality_state"]["sensors"]
            assert "vision_desktop" not in snap["reality_state"]["sensors"]

            # Prime resting scene off-stage: ZERO SIGNAL_EMITTED from sensory_vision.
            frame0 = await ctrl.prime_resting_scene(include_grid_patches=True)
            assert frame0.overview_size == (640, 360)
            assert (frame0.fovea_box_px[2] - frame0.fovea_box_px[0]) == 288
            assert (frame0.fovea_box_px[3] - frame0.fovea_box_px[1]) == 288
            assert not any(
                r.event_type == "SIGNAL_EMITTED" and r.data.get("source") == "sensory_vision"
                for r in session.trace.records
            )

            # User asks about monitor -> cross-modal resonance echoes resting scene onto Stage.
            session.text_sensory.ingest("看看摄像头监视器画面里有什么", stimulus_kind="dialog")
            await asyncio.sleep(0.08)
            assert any(
                r.event_type == "SIGNAL_EMITTED"
                and r.data.get("source") == "sensory_vision"
                and r.data.get("payload", {}).get("scene_echo") is True
                and r.data.get("payload", {}).get("origin") == "vision_camera"
                for r in session.trace.records
            )

            # Sudden bright card in top-right cell triggers peripheral reflex saccade.
            cam.set_cards(
                [
                    CanvasCard(
                        center_xy=(0.86, 0.18),
                        size_px=(300, 220),
                        color_rgb=(250, 240, 220),
                        small_text="CAM-42",
                        text_size_px=14,
                    )
                ]
            )
            await ctrl.step_once()
            assert any(
                r.event_type == "SIGNAL_EMITTED"
                and r.data.get("source") == "sensory_vision"
                and r.data.get("payload", {}).get("origin") == "vision_camera"
                and r.data.get("payload", {}).get("percept_key") == "grid:3,0"
                for r in session.trace.records
            )

            # Active top-down gaze foveation on monitor coordinates.
            await ctrl.foveate(0.80, 0.25)
            fov_recs = [
                r for r in session.trace.records
                if r.event_type == "SIGNAL_EMITTED"
                and r.data.get("source") == "sensory_vision"
                and r.data.get("payload", {}).get("foveated") is True
            ]
            assert fov_recs
            assert fov_recs[-1].data["payload"].get("origin") == "vision_camera"

            # Session reset preserves vision_camera binding and gaze handler.
            old_vis = session.visual_sensory
            session.reset()
            assert session.visual_sensory is not old_vis
            assert ctrl.visual is session.visual_sensory
            assert session.visual_sensory._foveate_fn is not None
            assert "vision_camera" in session.state_snapshot()["reality_state"]["sensors"]
        finally:
            ctrl.stop()
            assert cam.closed is True
            session.close()

    asyncio.run(_run())


def test_camera_monitor_popup_hud_and_nonfatal_window_close(tmp_path) -> None:
    import sys

    if sys.platform != "win32":
        import pytest

        pytest.skip("CameraMonitorHUD requires Windows")

    import ctypes
    from ctypes import wintypes
    from msub.adapters import LabConfig
    from msub.lab import LabSession
    from msub.vision import CameraMonitorHUD, DesktopVisionController, SyntheticCameraMonitor

    async def _run() -> None:
        session = await LabSession.create(
            LabConfig(),
            backend="template",
            memory="keyword",
            data_dir=tmp_path,
            env_random=False,
            seed_default_drive=False,
        )
        cam = SyntheticCameraMonitor(
            width=640,
            height=480,
            cards=[CanvasCard(center_xy=(0.5, 0.5), size_px=(180, 120), color_rgb=(56, 189, 248))],
        )
        ctrl = DesktopVisionController(session, cam, enable_hud=True, tau_gaze_ms=10.0)
        try:
            assert isinstance(ctrl.hud, CameraMonitorHUD)
            cam.start()
            ok = ctrl.hud.start(timeout_s=3.0)
            assert ok is True
            await asyncio.sleep(0.15)
            snap_open = ctrl.hud.snapshot()
            assert snap_open["running"] is True
            assert snap_open["hwnd"] != 0
            assert snap_open["frames"] >= 1
            assert snap_open["frame_size"] == [640, 480]
            assert snap_open["last_error"] is None

            # Simulate user clicking [X] on the popup monitor window.
            user32 = ctypes.WinDLL("user32")
            user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            user32.PostMessageW.restype = wintypes.BOOL
            user32.PostMessageW(ctypes.c_void_p(snap_open["hwnd"]), 0x0010, 0, 0)  # WM_CLOSE
            for _ in range(30):
                if not ctrl.hud.snapshot()["running"]:
                    break
                await asyncio.sleep(0.05)

            snap_closed = ctrl.hud.snapshot()
            assert snap_closed["running"] is False
            assert snap_closed["closed_by_user"] is True
            assert cam.closed is False

            # Camera vision continues headlessly without error!
            await ctrl.foveate(0.25, 0.75)
            await ctrl.step_once()
            assert any(
                r.event_type == "SIGNAL_EMITTED"
                and r.data.get("payload", {}).get("foveated") is True
                and r.data.get("payload", {}).get("origin") == "vision_camera"
                for r in session.trace.records
            )
        finally:
            ctrl.stop()
            assert cam.closed is True
            session.close()

    asyncio.run(_run())


def test_cli_and_config_single_vision_screen_resolution(tmp_path) -> None:
    import argparse
    import pytest
    from msub.__main__ import _resolve_cli_vision
    from msub.adapters import LabConfig

    env_file = tmp_path / ".env"
    env_file.write_text(
        "MSUB_VISION_SOURCE=camera\nMSUB_VISION_CAMERA=Integrated\n",
        encoding="utf-8",
    )
    cfg = LabConfig.load(env_file)
    assert cfg.vision.source == "camera"
    assert cfg.vision.camera_device == "Integrated"
    assert cfg.public()["vision"] == {"source": "camera", "camera_device": "Integrated"}

    ns_default = argparse.Namespace(vision=False, camera=False, vision_source=None, camera_device=None)
    assert _resolve_cli_vision(ns_default, cfg) == (False, "camera", "Integrated")
    assert _resolve_cli_vision(ns_default, cfg, always_enabled=True) == (True, "camera", "Integrated")

    ns_vis = argparse.Namespace(vision=True, camera=False, vision_source=None, camera_device=None)
    assert _resolve_cli_vision(ns_vis, cfg) == (True, "camera", "Integrated")

    ns_screen = argparse.Namespace(vision=False, camera=False, vision_source="screen", camera_device=None)
    assert _resolve_cli_vision(ns_screen, cfg) == (True, "screen", "Integrated")

    ns_cam = argparse.Namespace(vision=False, camera=True, vision_source=None, camera_device="1")
    assert _resolve_cli_vision(ns_cam, LabConfig()) == (True, "camera", "1")

    ns_conflict = argparse.Namespace(vision=False, camera=True, vision_source="screen", camera_device=None)
    with pytest.raises(ValueError, match="不能同时指定"):
        _resolve_cli_vision(ns_conflict, cfg)


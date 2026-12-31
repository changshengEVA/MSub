"""Deterministic mechanism invariant tests on VirtualClock (architecture §6.3)."""
from __future__ import annotations

from msub.contracts import SignalKind
from msub.core import P_MIN, UnconsciousContainer, ValveParams, VirtualClock, kappa_at, presence, urgency
from msub.subsystems import (
    ActionSubsystem,
    BaseSubsystem,
    ReasoningSubsystem,
    DriveSubsystem,
    IntentionSubsystem,
    KeywordMemoryStore,
    MemorySubsystem,
    TextSensorySubsystem,
    TemplateBackend,
)


class _Probe(BaseSubsystem):
    def __init__(self, name: str = "probe") -> None:
        super().__init__(name)


def _ignitions(container: UnconsciousContainer, focus_id: str | None = None):
    out = []
    for rec in container.trace.records:
        if rec.event_type != "IGNITION_BROADCAST":
            continue
        if focus_id is None or rec.data["focus_id"] == focus_id:
            out.append(rec)
    return out


# 1. Single discharge assertion
def test_invariant_1_single_discharge_and_monotonic_presence() -> None:
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    probe = _Probe()
    container = UnconsciousContainer(clock, [sensory, probe])

    s_env = sensory.ingest("一次性外部脉冲", stimulus_kind="dialog", u0=0.85, p0=0.9, tau_p_ms=5_000)
    seen_p: list[float] = []
    orig_on_b = probe.on_broadcast

    def _capture(pkt, ctx):
        for item in pkt.stage:
            if item.signal_id == s_env.signal_id:
                seen_p.append(item.presence_p)
        orig_on_b(pkt, ctx)

    probe.on_broadcast = _capture  # type: ignore[method-assign]

    for k in range(1, 15):
        clock.advance_to(k * 2_000)
        probe.emit(SignalKind.CUSTOM, {"text": f"p{k}"}, p0=0.9, u0=0.95, tau_p_ms=3_000)

    clock.run_for(30_000)
    assert len(_ignitions(container, s_env.signal_id)) == 1
    assert len(seen_p) >= 2
    assert all(seen_p[i] > seen_p[i + 1] for i in range(len(seen_p) - 1))


# 2. Busy-gap suppression (short interruption rebounds, long interaction evaporates)
def test_invariant_2_busy_gap_short_and_long() -> None:
    # Short interruption: rebounds after sensory cools down.
    clock1 = VirtualClock(0)
    sensory1 = TextSensorySubsystem()
    probe1 = _Probe()
    c1 = UnconsciousContainer(clock1, [sensory1, probe1])

    open_env = probe1.emit(
        SignalKind.CUSTOM,
        {"text": "未闭合想法"},
        p0=0.9,
        u0=0.45,
        tau_p_ms=30_000,
        tau_r_ms=3_000,
        kappa=0.6,
    )
    clock1.advance_to(1_000)
    sensory1.ingest("打断一", stimulus_kind="dialog")
    clock1.advance_to(3_500)
    sensory1.ingest("打断二", stimulus_kind="dialog")
    clock1.advance_to(30_000)

    times = [rec.timestamp_ms for rec in _ignitions(c1, open_env.signal_id)]
    assert times[0] == 0
    assert not any(1_000 <= t <= 5_500 for t in times)
    assert any(5_500 < t <= 30_000 for t in times)

    # Long interaction: 5 min of pulses every 2.5s causes open_env to evaporate without rebound.
    clock2 = VirtualClock(0)
    sensory2 = TextSensorySubsystem()
    probe2 = _Probe()
    c2 = UnconsciousContainer(clock2, [sensory2, probe2])

    open_env2 = probe2.emit(
        SignalKind.CUSTOM,
        {"text": "会被长对话淹没的想法"},
        p0=0.9,
        u0=0.45,
        tau_p_ms=30_000,
        tau_r_ms=3_000,
        kappa=0.6,
    )
    clock2.advance_to(1_000)
    sensory2.ingest("连续对话 0", stimulus_kind="dialog")
    for k in range(1, 121):
        clock2.advance_to(1_000 + k * 2_500)
        sensory2.ingest(f"连续对话 {k}", stimulus_kind="dialog")
    clock2.run_for(30_000)

    times2 = [rec.timestamp_ms for rec in _ignitions(c2, open_env2.signal_id)]
    assert times2 == [0]


# 3. Closure zero-replay assertion
def test_invariant_3_closure_zero_replay() -> None:
    clock = VirtualClock(0)
    probe = _Probe()
    container = UnconsciousContainer(clock, [probe])

    open_env = probe.emit(
        SignalKind.CUSTOM,
        {"text": "待闭合"},
        p0=0.9,
        u0=0.45,
        tau_p_ms=30_000,
        tau_r_ms=3_000,
        kappa=0.6,
    )
    assert len(_ignitions(container, open_env.signal_id)) == 1

    # Close at 1_000ms (after first broadcast, before natural rebound).
    clock.advance_to(1_000)
    assert presence(open_env, 1_000) > 0.6
    open_env.kappa = 0.0
    container.ctx.notify_signal_changed()

    for t in (5_000, 10_000, 15_000, 20_000, 30_000, 60_000, 120_000):
        clock.advance_to(t)
        assert urgency(open_env, t) == 0.0

    assert len(_ignitions(container, open_env.signal_id)) == 1


# 4. Night wakeup, anti-deadlock rest, and IDLE_SLEEP when closed
def test_invariant_4_night_wakeup_and_idle_sleep() -> None:
    clock = VirtualClock(0)
    drive = DriveSubsystem()
    store = KeywordMemoryStore()
    memory = MemorySubsystem(store)
    container = UnconsciousContainer(clock, [drive, memory])

    memory.add_memory("年底工作计划还没有确定最终方向")
    memory.add_memory("年底工作要提前整理好项目成果和简历")
    d_env = drive.add("年底工作还没着落", last_fired_offset_ms=2 * 3_600_000)

    # Off-stage drive has P == 0 before waking.
    assert presence(d_env, 0) == 0.0

    # Advance 4 hours; drive should wake naturally around +2.36h.
    clock.run_for(4 * 3_600_000)
    drive_hits = _ignitions(container, d_env.signal_id)
    assert len(drive_hits) == 1
    wake_t = drive_hits[0].timestamp_ms
    assert int(2.2 * 3_600_000) <= wake_t <= int(2.6 * 3_600_000)

    # After firing, on-stage P(t) decays back to 0 within ~2 minutes while kappa stays alive off-stage.
    assert presence(d_env, wake_t + 180_000) <= P_MIN
    assert kappa_at(d_env, wake_t + 180_000) > ValveParams().u_floor

    # Echo chain settles quickly; no further ignition in next 1h, and next wake >= 1h away.
    all_after = [r for r in _ignitions(container) if r.timestamp_ms > wake_t + 60_000]
    assert not any(r.timestamp_ms <= wake_t + 3_600_000 for r in all_after)
    assert clock.pending_count() <= 1
    if container.next_wake_ms is not None:
        assert container.next_wake_ms - clock.now_ms() >= 3_600_000 - 1_000

    # Variant: closing the drive yields IDLE_SLEEP and zero pending timers.
    clock2 = VirtualClock(0)
    drive2 = DriveSubsystem()
    c2 = UnconsciousContainer(clock2, [drive2])
    d2 = drive2.add("已了结的长期关切", last_fired_offset_ms=2 * 3_600_000)
    drive2.close(d2.signal_id)
    clock2.run_for(1_000)
    assert any(r.event_type == "IDLE_SLEEP" for r in c2.trace.records)
    assert clock2.pending_count() == 0


# 5. Intention daytime recovery, cue-triggered ignition, and natural expiry
def test_invariant_5_intention_recovery_cue_and_expiry() -> None:
    # Daytime recovery after 4 min of dialog pulses.
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    intention = IntentionSubsystem()
    c = UnconsciousContainer(clock, [sensory, intention])

    intent = intention.add("帮对方对比两份周报差异")
    assert len(_ignitions(c, intent.signal_id)) == 1

    last_pulse = 0
    for k in range(1, 97):  # 4 minutes at 2.5s intervals
        last_pulse = k * 2_500
        clock.advance_to(last_pulse)
        sensory.ingest(f"聊点别的 {k}", stimulus_kind="dialog")

    during = [r for r in _ignitions(c, intent.signal_id) if 0 < r.timestamp_ms <= last_pulse]
    assert during == []

    clock.advance_to(last_pulse + 60_000)
    recovered = [r for r in _ignitions(c, intent.signal_id) if r.timestamp_ms > last_pulse]
    assert len(recovered) >= 1
    # Verify recovery happened in daytime (Theta still clearly above U_floor).
    assert recovered[0].data["theta"] > ValveParams().u_floor + 0.1

    # Cue-triggered ignition.
    clock_cue = VirtualClock(0)
    sensory_cue = TextSensorySubsystem()
    intention_cue = IntentionSubsystem()
    c_cue = UnconsciousContainer(clock_cue, [sensory_cue, intention_cue])
    cue_env = intention_cue.add("把结论发给小张", cue="小张")
    assert _ignitions(c_cue, cue_env.signal_id) == []

    clock_cue.advance_to(5_000)
    sensory_cue.ingest("刚看到小张上线了", stimulus_kind="dialog")
    cue_hits = _ignitions(c_cue, cue_env.signal_id)
    assert len(cue_hits) == 1
    assert cue_hits[0].timestamp_ms - 5_000 <= 5

    # Natural expiry under constant high busy Theta for 10h.
    clock_exp = VirtualClock(0)
    intention_exp = IntentionSubsystem()
    busy = _Probe("busy")
    c_exp = UnconsciousContainer(clock_exp, [intention_exp, busy])
    for i in range(3):
        busy.emit(
            SignalKind.EFFERENCE_COPY,
            {"text": f"b{i}"},
            p0=1.0,
            u0=0.0,
            tau_p_ms=1e12,
            stage_onset_ms=0,
            notify=False,
        )
    busy_env = intention_exp.add("会被压制过期的临时意图")
    c_exp.evaluate()
    assert _ignitions(c_exp, busy_env.signal_id) == []

    clock_exp.run_for(10 * 3_600_000)
    assert _ignitions(c_exp, busy_env.signal_id) == []
    assert all(e.signal_id != busy_env.signal_id for e in intention_exp.observe_envelopes(clock_exp.now_ms()))


# 6. Pruner visibility window alignment + no focus duplication + no internal IDs
def test_invariant_6_pruner_drops_evaporated_thoughts() -> None:
    class _DistinctBackend:
        def __init__(self) -> None:
            self.requests = []
            self._texts = ["早期旧念头ALPHA", "中期念头GAMMA", "最新念头DELTA"]

        async def stream(self, request):
            idx = len(self.requests)
            self.requests.append(request)
            txt = self._texts[idx] if idx < len(self._texts) else "收尾"
            yield f"<thought>（默念）{txt}</thought>"

    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    recorder = _DistinctBackend()
    consciousness = ReasoningSubsystem(recorder, startup_latency_ms=0)
    UnconsciousContainer(clock, [sensory, consciousness])

    sensory.ingest("第一句话", stimulus_kind="dialog")
    clock.run_for(2_000)
    assert len(recorder.requests) == 1

    # Advance 200s so thought A (tau_p=30s) has P <= P_MIN.
    clock.advance_to(200_000)
    sensory.ingest("第二句话（最近）", stimulus_kind="env")
    clock.run_for(100)
    assert len(recorder.requests) == 2

    # Inject a fresh recent clause right before a third broadcast.
    recent_env = consciousness.emit(
        SignalKind.THOUGHT,
        {"text": "新鲜念头BETA"},
        p0=0.8,
        u0=0.05,
        tau_p_ms=30_000,
        notify=False,
    )
    assert recent_env.onset_ms == clock.now_ms()
    sensory.ingest("第三句话", stimulus_kind="dialog")
    clock.run_for(100)
    assert len(recorder.requests) == 3

    req = recorder.requests[-1]
    user_msg = req.messages[1]["content"]
    assert "早期旧念头ALPHA" not in user_msg
    assert "新鲜念头BETA" in user_msg
    # Focus must NOT be duplicated in "舞台其它在场信号" and internal signal_ids must NOT leak.
    assert user_msg.count("第三句话") == 1
    assert "sensory_text:" not in user_msg
    assert "consciousness:" not in user_msg


# 7. Off-stage latent signals (drive, unmatched cue intention, suppressed env) NEVER leak into Stage/LLM/Theta
def test_offstage_latent_signals_never_leak_into_stage_prompt_or_theta() -> None:
    class _CaptureBackend:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            yield "<thought>（默念）嗯。</thought>"

    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    drive = DriveSubsystem()
    intention = IntentionSubsystem()
    backend = _CaptureBackend()
    cons = ReasoningSubsystem(backend, startup_latency_ms=0)
    container = UnconsciousContainer(clock, [sensory, drive, intention, cons])

    # Latent off-stage drive and unmatched cue intention.
    drive.add("年底工作还没着落", last_fired_offset_ms=2 * 3_600_000)
    intention.add("把结论发给小张", cue="小张")

    # Unrelated dialog: theta must start at bare U_floor = 0.12 (zero self-suppression, zero latent inflation).
    sensory.ingest("昨天晚上熬夜了，今天有点困", stimulus_kind="dialog")
    clock.run_for(200)

    b1 = _ignitions(container)[0]
    assert b1.data["theta"] == ValveParams().u_floor
    assert b1.data["stage_ids"] == ["sensory_text:1"]
    prompt = "\n".join(m["content"] for m in backend.requests[0].messages)
    assert "年底工作还没着落" not in prompt
    assert "把结论发给小张" not in prompt
    assert "drive:" not in prompt
    assert "intention:" not in prompt

    # Suppressed weak env noise while stage is busy must NOT enter next broadcast's stage.
    clock.advance_to(1_000)
    busy_probe = sensory.ingest("连续对话一", stimulus_kind="dialog")
    # Artificially raise Theta above env default (0.62) via on-stage efference copies.
    for i in range(4):
        cons.emit(
            SignalKind.EFFERENCE_COPY,
            {"text": f"busy{i}"},
            p0=0.9,
            u0=0.02,
            tau_p_ms=20_000,
            stage_onset_ms=clock.now_ms(),
            notify=False,
        )
    weak = sensory.ingest("窗外微弱树叶声", stimulus_kind="env", u0=0.50)
    assert len(_ignitions(container, weak.signal_id)) == 0
    sensory.ingest("高优打断事件", stimulus_kind="dialog", u0=0.95)
    clock.run_for(100)
    last_b = _ignitions(container)[-1]
    assert weak.signal_id not in last_b.data["stage_ids"]
    assert busy_probe.signal_id in last_b.data["stage_ids"]


# 8. Autonomous progress refresh & closure without closes/advances IDs
def test_autonomous_intention_and_drive_resolution() -> None:
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    thought_probe = _Probe("consciousness")
    intention = IntentionSubsystem()
    drive = DriveSubsystem()
    UnconsciousContainer(clock, [sensory, thought_probe, intention, drive])

    d_env = drive.add("年底工作还没着落", last_fired_offset_ms=2 * 3_600_000)
    i_env = intention.add("帮对方对比两份周报差异")
    clock.run_for(500)
    assert i_env.kappa > 0.0 and d_env.kappa > 0.0

    # Related thought refreshes intention without closing it.
    clock.advance_to(20_000)
    thought_probe.emit(SignalKind.THOUGHT, {"text": "正在看这两份周报差异"}, p0=0.8, u0=0.85, tau_p_ms=20_000)
    clock.run_for(100)
    assert i_env.kappa > 0.0
    assert i_env.onset_ms == 20_000

    # Anxiety mention must NOT close drive.
    clock.advance_to(30_000)
    sensory.ingest("年底工作还没着落，好焦虑啊", stimulus_kind="dialog")
    clock.run_for(100)
    assert d_env.kappa > 0.0

    # Resolution evidence closes both autonomously without any signal_id!
    clock.advance_to(40_000)
    sensory.ingest("太好了，年底工作已经着落了，拿到offer了", stimulus_kind="dialog")
    clock.run_for(100)
    assert d_env.kappa == 0.0

    clock.advance_to(50_000)
    sensory.ingest("两份周报差异已经对比完了", stimulus_kind="dialog")
    clock.run_for(100)
    assert i_env.kappa == 0.0


# Consciousness mechanics: interrupt splicing, deferred baton closure, own rebound
def test_consciousness_interrupt_baton_and_rebound() -> None:
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    backend = TemplateBackend(pace_ms=600)
    consciousness = ReasoningSubsystem(backend, startup_latency_ms=0)
    action = ActionSubsystem()
    container = UnconsciousContainer(clock, [sensory, consciousness, action])

    # Mid-stream interrupt at +200ms while waiting 600ms between thought and volition.
    sensory.ingest("能帮我看看吗？", stimulus_kind="dialog")
    clock.advance_to(200)
    assert consciousness.is_streaming
    sensory.ingest("等等，先看这个！", stimulus_kind="dialog")
    clock.run_for(5_000)

    interrupts = [r for r in container.trace.records if r.event_type == "STREAM_INTERRUPTED"]
    assert len(interrupts) >= 1
    assert "注意到" in interrupts[0].data["prefix"]

    # Deferred baton closure: interrupting before the first chunk of a rebound must NOT lose kappa!
    class _SlowReboundBackend:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            idx = len(self.requests)
            self.requests.append(request)
            if idx == 0:
                yield '<thought open="1">（默念）这是个悬而未决的问题？</thought>'
            elif idx == 1:
                # Rebound generation stalls before emitting first chunk.
                await request.sleep(2_000)
                yield "<thought>（默念）不会被吐出</thought>"
            else:
                yield "<thought>（默念）先回应打断。</thought>"

    clock_b = VirtualClock(0)
    sensory_b = TextSensorySubsystem()
    rec_b = _SlowReboundBackend()
    cons_b = ReasoningSubsystem(rec_b, startup_latency_ms=0)
    UnconsciousContainer(clock_b, [sensory_b, cons_b])

    sensory_b.ingest("触发问题", stimulus_kind="env")
    clock_b.advance_to(5_000)
    # Rebound started (idx==1) and stalled waiting 2000ms. Verify open env STILL has kappa > 0!
    open_env = cons_b.get("reasoning:1")
    assert open_env is not None and open_env.kappa > 0.0
    sensory_b.ingest("外部临时插话", stimulus_kind="dialog")
    clock_b.run_for(100)
    # Because idx==1 was interrupted before emitting any clause, open_env kappa MUST remain intact!
    assert open_env.kappa > 0.0

    # Normal rebound without pre-first-chunk interrupt closes baton exactly once.
    class _OpenOnceBackend:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                yield '<thought open="1">（默念）这是个悬而未决的问题？</thought>'
            else:
                yield "<thought>（默念）接上刚才，想明白了。</thought>"

    clock2 = VirtualClock(0)
    sensory2 = TextSensorySubsystem()
    rec2 = _OpenOnceBackend()
    cons2 = ReasoningSubsystem(rec2, startup_latency_ms=0)
    UnconsciousContainer(clock2, [sensory2, cons2])

    sensory2.ingest("触发问题", stimulus_kind="env")
    clock2.advance_to(20_000)
    # Initial generation + exactly 1 rebound generation (closed thoughts must not self-loop).
    assert len(rec2.requests) == 2
    first_env = cons2.get("reasoning:1")
    assert first_env is not None and first_env.kappa == 0.0
    open_envs = [e for e in cons2.observe_envelopes(clock2.now_ms()) if e.kappa > 0.0]
    assert open_envs == []


def test_persona_injection_preserves_protocol_and_zero_theta_inflation() -> None:
    from msub.subsystems.reasoning import SYSTEM_PROMPT, build_system_prompt

    assert build_system_prompt(None) == SYSTEM_PROMPT
    assert build_system_prompt("   ") == SYSTEM_PROMPT

    class _CaptureBackend:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            yield "<thought>（默念）嗯。</thought>"

    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    backend = _CaptureBackend()
    cons = ReasoningSubsystem(backend, persona="说话简短温和，像熟人夜聊。", startup_latency_ms=0)
    container = UnconsciousContainer(clock, [sensory, cons])

    sensory.ingest("夜深了", stimulus_kind="dialog")
    clock.run_for(100)

    b1 = _ignitions(container)[0]
    assert b1.data["theta"] == ValveParams().u_floor
    sys_msg = backend.requests[0].messages[0]["content"]
    assert SYSTEM_PROMPT in sys_msg
    assert "说话简短温和，像熟人夜聊。" in sys_msg

    # Hot-update persona without restarting runtime.
    cons.set_persona("冷静干练，直击重点。")
    clock.advance_to(30_000)
    sensory.ingest("汇报进度", stimulus_kind="dialog")
    clock.run_for(100)
    sys_msg2 = backend.requests[1].messages[0]["content"]
    assert "冷静干练，直击重点。" in sys_msg2
    assert "熟人夜聊" not in sys_msg2


# ---- Stage 4.1 v2 Mechanism Invariant Probes ----


def test_v2_coalition_merge_root_freeze_zero_theta_inflation_and_dissolve() -> None:
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    probe = _Probe()
    container = UnconsciousContainer(clock, [sensory, probe])

    # TRACE_META(dynamics_version=2) emitted first.
    assert container.trace.records[0].event_type == "TRACE_META"
    assert container.trace.records[0].data["dynamics_version"] == 2

    root = sensory.ingest("一级根锚点", stimulus_kind="dialog", u0=0.90, p0=0.90, tau_p_ms=5_000)
    # Two-hop companion chain: comp_a -> root, comp_b -> comp_a.
    comp_a = probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "一跳伴随A"},
        p0=0.80,
        u0=0.0,
        tau_p_ms=30_000,
        anchor_id=root.signal_id,
    )
    comp_b = probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "二跳伴随B"},
        p0=0.80,
        u0=0.0,
        tau_p_ms=30_000,
        anchor_id=comp_a.signal_id,
    )
    # Both must freeze anchor_id to root and enter stage immediately.
    assert comp_a.anchor_id == root.signal_id
    assert comp_b.anchor_id == root.signal_id
    assert comp_a.stage_onset_ms == 0
    assert comp_b.stage_onset_ms == 0

    # Add 5 more companions: Theta must NOT increase at all!
    ver_before, stage_before = container.ctx.sample_stage()
    assert len(stage_before) == 3
    for i in range(5):
        probe.emit(
            SignalKind.MEMORY_ECHO,
            {"text": f"额外伴随{i}"},
            p0=0.90,
            u0=0.0,
            tau_p_ms=30_000,
            anchor_id=root.signal_id,
        )
    ver_after, stage_after = container.ctx.sample_stage()
    assert ver_after > ver_before
    assert len(stage_after) == 8

    # Intermediate removal of comp_a must NOT break comp_b.
    probe._store.remove(comp_a.signal_id)
    container.evaluate()
    assert comp_b.p0 > 0.0

    # Check Theta equals single-root Theta (zero companion inflation).
    envs_now = [e for s in container.subsystems for e in s.observe_envelopes(clock.now_ms())]
    env_map = {e.signal_id: e for e in envs_now}
    from msub.core.dynamics import theta as _theta
    th_all, p_sum_all = _theta(envs_now, 0, container.params)
    th_root, p_sum_root = _theta([root], 0, container.params)
    assert abs(th_all - th_root) < 1e-12
    assert abs(p_sum_all - p_sum_root) < 1e-12

    # When root fades past p_min (~19.04s), ALL companions drop to P=0.0 simultaneously!
    clock.advance_to(25_000)
    assert presence(root, 25_000) <= P_MIN
    assert presence(comp_b, 25_000, env_map={root.signal_id: root, comp_b.signal_id: comp_b}) == 0.0
    container.evaluate()
    assert any(r.event_type == "COALITION_DISSOLVED" for r in container.trace.records)


def test_v2_coalition_dissolution_irreversible_on_root_refire() -> None:
    clock = VirtualClock(0)
    probe = _Probe()
    container = UnconsciousContainer(clock, [probe])

    # Root with kappa > 0 fires at t=0, fades past p_min (~5.7s for tau_p=1500),
    # then re-ignites (~18.6s for tau_r=60000, kappa=0.45).
    root = probe.emit(
        SignalKind.EPISODIC_INTENTION,
        {"text": "可重燃根"},
        p0=0.90,
        u0=0.85,
        tau_p_ms=1_500,
        tau_r_ms=60_000,
        tau_kappa_ms=300_000,
        kappa=0.45,
    )
    comp = probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "旧伴随"},
        p0=0.80,
        u0=0.0,
        tau_p_ms=60_000,
        anchor_id=root.signal_id,
    )
    assert comp.stage_onset_ms == 0

    # Advance past both root fade-out (~5.7s) and re-ignition (~18.6s).
    clock.advance_to(30_000)
    root_igns = _ignitions(container, root.signal_id)
    assert len(root_igns) >= 2
    assert any(
        r.event_type == "COALITION_DISSOLVED" and r.data["signal_id"] == comp.signal_id
        for r in container.trace.records
    )
    # Companion must remain permanently sealed (p0 == 0.0) and never resurrect on root's 2nd ignition!
    assert comp.p0 == 0.0
    assert comp.signal_id not in root_igns[-1].data["stage_ids"]


def test_v2_companion_promotion_and_expired_root_fallback() -> None:
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    probe = _Probe()
    container = UnconsciousContainer(clock, [sensory, probe])

    root = sensory.ingest("当前主焦点", stimulus_kind="dialog", u0=0.90, p0=0.90, tau_p_ms=4_000)
    # Urgent companion wins Focus -> promoted to root (anchor_id becomes None)!
    deep = probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "深层记忆夺冠晋升"},
        p0=0.75,
        u0=0.92,
        tau_p_ms=20_000,
        tau_u_ms=1500,
        anchor_id=root.signal_id,
    )
    assert deep.anchor_id is None
    assert deep.fired_count == 1
    assert any(
        r.event_type == "IGNITION_BROADCAST"
        and r.data["focus_id"] == deep.signal_id
        and r.data.get("promoted_from_anchor") == root.signal_id
        for r in container.trace.records
    )

    # Even after root fades, promoted signal stays alive on stage as its own root!
    clock.advance_to(20_000)
    assert presence(root, 20_000) <= P_MIN
    assert presence(deep, 20_000) > P_MIN

    # Faded root + urgent companion (e.g. long-running action failure) -> stripped to root pulse & fires!
    fail_sig = probe.emit(
        SignalKind.EFFERENCE_COPY,
        {"text": "长时动作受阻", "failed": True},
        p0=0.85,
        u0=0.82,
        tau_p_ms=10_000,
        tau_u_ms=1500,
        anchor_id=root.signal_id,
    )
    assert fail_sig.anchor_id is None
    assert len(_ignitions(container, fail_sig.signal_id)) == 1

    # Faded root + zero-U pure companion -> evaporates cleanly.
    pure_dead = probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "迟到零张力伴随"},
        p0=0.70,
        u0=0.0,
        tau_p_ms=10_000,
        anchor_id=root.signal_id,
    )
    assert pure_dead.p0 == 0.0
    assert len(_ignitions(container, pure_dead.signal_id)) == 0


def test_v2_multiple_intentions_theta_baseline() -> None:
    clock = VirtualClock(0)
    intention = IntentionSubsystem()
    container = UnconsciousContainer(clock, [intention])

    for i in range(3):
        intention.add(f"未决事项{i}", cue=f"线索{i}")
    # Dormant off-stage intentions keep Theta at bare U_floor = 0.12.
    envs = intention.observe_envelopes(clock.now_ms())
    from msub.core.dynamics import theta as _theta
    th, p_sum = _theta(envs, clock.now_ms(), container.params)
    assert p_sum == 0.0
    assert th == ValveParams().u_floor


def test_v2_reasoning_wakeup_gates_and_source_monitoring() -> None:
    class _CaptureBackend:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            yield "<thought>静默观察。</thought>"

    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    probe = _Probe()
    backend = _CaptureBackend()
    reasoning = ReasoningSubsystem(backend, startup_latency_ms=250, wake_urgency_floor=0.60)
    container = UnconsciousContainer(clock, [sensory, probe, reasoning])

    # Put an old unclosed root item on Stage, then send a weak env pulse (u0=0.52 < 0.60).
    probe.emit(
        SignalKind.THOUGHT,
        {"text": "旧未决念头"},
        p0=0.70,
        u0=0.90,
        tau_p_ms=30_000,
        tau_r_ms=60_000,
        kappa=0.35,
    )
    clock.run_for(300)
    req_before = len(backend.requests)
    # Weak env pulse (< 0.60) must NOT wake sleeping Reasoning even with an unclosed item on stage!
    sensory.ingest("轻微画面变化", stimulus_kind="env", u0=0.52)
    clock.run_for(400)
    assert len(backend.requests) == req_before

    # Weak MEMORY_ECHO (< 0.60) must NOT wake sleeping Reasoning either!
    probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "微弱旧回声"},
        p0=0.70,
        u0=0.45,
        tau_p_ms=20_000,
    )
    clock.run_for(400)
    assert len(backend.requests) == req_before

    # Strong MEMORY_ECHO (>= 0.60) wakes Reasoning with internal recall framing (NOT imperative 当前焦点).
    probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "主动回想出的关键线索"},
        p0=0.70,
        u0=0.85,
        tau_p_ms=20_000,
    )
    clock.run_for(400)
    assert len(backend.requests) == req_before + 1
    user_msg = backend.requests[-1].messages[1]["content"]
    assert "刚浮现的内部记忆回想" in user_msg
    assert "当前焦点 [" not in user_msg

    # Consecutive structurally identical env lines fold in WorkingMemoryBuffer.
    clock.advance_to(10_000)
    sensory.ingest("监视器屏幕区域(1,2)发生画面变化", stimulus_kind="env", origin="vision_desktop", u0=0.70)
    clock.advance_to(11_000)
    sensory.ingest("监视器屏幕区域(3,2)发生画面变化", stimulus_kind="env", origin="vision_desktop", u0=0.70)
    clock.advance_to(12_000)
    lines = reasoning.working_memory.render_lines(clock.now_ms())
    assert any("连续 2 次环境动静" in ln for ln in lines)

    # Companion merged inside 250ms startup window is visible via sample_stage() and logged in DIAG_LLM_CONTEXT.
    clock.advance_to(30_000)
    req_idx = len(backend.requests)
    dlg = sensory.ingest("问个问题", stimulus_kind="dialog", origin="chat_desktop", u0=0.90)
    clock.advance_to(30_100)
    probe.emit(
        SignalKind.MEMORY_ECHO,
        {"text": "潜伏窗内并入的伴随记忆"},
        p0=0.75,
        u0=0.0,
        tau_p_ms=20_000,
        anchor_id=dlg.signal_id,
    )
    clock.advance_to(30_350)
    assert len(backend.requests) == req_idx + 1
    assert "潜伏窗内并入的伴随记忆" in backend.requests[-1].messages[1]["content"]
    ctx_recs = [r for r in container.trace.records if r.event_type == "DIAG_LLM_CONTEXT"]
    assert ctx_recs[-1].data["companion_count"] >= 1
    assert "stage_version" in ctx_recs[-1].data

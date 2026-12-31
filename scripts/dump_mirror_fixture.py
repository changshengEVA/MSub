"""Dump a deterministic VirtualClock trace + P/U/Theta ground-truth fixture for JS mirror parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msub.contracts import SignalKind  # noqa: E402
from msub.core import (  # noqa: E402
    DYNAMICS_VERSION,
    P_MIN,
    UnconsciousContainer,
    ValveParams,
    VirtualClock,
    kappa_at,
    presence,
    theta,
    urgency,
    vitality,
)
from msub.lab.tracks import load_builtin_track, schedule_track  # noqa: E402
from msub.subsystems import (  # noqa: E402
    ActionSubsystem,
    BaseSubsystem,
    DriveSubsystem,
    IntentionSubsystem,
    KeywordMemoryStore,
    MemorySubsystem,
    ReasoningSubsystem,
    TemplateBackend,
    TextSensorySubsystem,
)

START_MS = 21 * 3_600_000 + 40 * 60_000


class _FixtureProbe(BaseSubsystem):
    def __init__(self) -> None:
        super().__init__("probe")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate JS mirror parity fixture.")
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Write tests/fixtures/mirror_fixture_v2.json covering v2 coalition/tau_u/T_abs dynamics.",
    )
    args = parser.parse_args()

    clock = VirtualClock(start_ms=START_MS)
    sensory = TextSensorySubsystem()
    memory = MemorySubsystem(KeywordMemoryStore())
    reasoning = ReasoningSubsystem(TemplateBackend(pace_ms=600))
    intention = IntentionSubsystem()
    drive = DriveSubsystem()
    action = ActionSubsystem()
    probe = _FixtureProbe()
    subs = [sensory, memory, reasoning, intention, drive, action]
    if args.v2:
        subs.append(probe)
    container = UnconsciousContainer(clock, subs, params=ValveParams())

    drive.add("年底工作还没着落", last_fired_offset_ms=2 * 3_600_000)
    memory.add_memory("三苏祠在眉山市东坡区，离三苏路不远")
    track = load_builtin_track("demo_ask_way")

    def _dispatch(ev: dict) -> None:
        t = ev.get("type")
        txt = ev.get("text", "")
        if t == "dialog":
            sensory.ingest(txt, stimulus_kind="dialog")
        elif t == "intention":
            intention.add(txt)

    schedule_track(track, clock, _dispatch)

    if args.v2:
        # Exercise anchored companion merge, promotion, dissolution, and short-lived pre-ignition pulse.
        def _inject_v2_cases() -> None:
            root = sensory.ingest("主线对话触发锚点", stimulus_kind="dialog", u0=0.90, p0=0.90, tau_p_ms=6_000.0)
            probe.emit(
                SignalKind.MEMORY_ECHO,
                {"text": "零张力伴随记忆"},
                p0=0.70,
                u0=0.0,
                tau_p_ms=20_000.0,
                anchor_id=root.signal_id,
            )
            probe.emit(
                SignalKind.SENSORY_ONSET,
                {"text": "将被压制并短命消散的脉冲"},
                p0=0.70,
                u0=0.25,
                tau_p_ms=20_000.0,
                tau_u_ms=1500.0,
            )

        def _inject_promotion() -> None:
            root2 = sensory.ingest("晋升测试锚点", stimulus_kind="dialog", u0=0.90, p0=0.90, tau_p_ms=6_000.0)
            probe.emit(
                SignalKind.MEMORY_ECHO,
                {"text": "夺冠晋升为根的深层记忆"},
                p0=0.75,
                u0=0.95,
                tau_p_ms=20_000.0,
                tau_u_ms=1500.0,
                anchor_id=root2.signal_id,
            )

        clock.schedule_at(START_MS + 65_000, _inject_v2_cases)
        clock.schedule_at(START_MS + 95_000, _inject_promotion)

    # Mid-run parameter change to verify versioned PARAMS_CHANGED parity.
    clock.schedule_at(START_MS + 45_000, lambda: container.set_params(ValveParams(u_floor=0.18, beta=0.15)))

    sample_count = 360 if args.v2 else 300
    duration_ms = 120_000
    samples: list[dict] = []

    for i in range(sample_count):
        target = START_MS + int((i * duration_ms) / (sample_count - 1))
        clock.advance_to(target)
        now = clock.now_ms()
        live_envs = []
        for sub in container.subsystems:
            live_envs.extend(sub.observe_envelopes(now))
        env_map = {e.signal_id: e for e in live_envs}
        th, _ = theta(live_envs, now, container.params)
        env_values = {}
        for env in live_envs:
            if vitality(env, now, env_map=env_map, p_min=container.params.p_min) > P_MIN:
                env_values[env.signal_id] = {
                    "p": presence(env, now, env_map=env_map, p_min=container.params.p_min),
                    "u": urgency(env, now),
                    "kappa": kappa_at(env, now),
                }
        samples.append({"t": now, "theta": th, "envs": env_values})

    filename = "mirror_fixture_v2.json" if args.v2 else "mirror_fixture.json"
    out_path = ROOT / "tests" / "fixtures" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dynamics_version": DYNAMICS_VERSION,
        "start_ms": START_MS,
        "records": [r.to_dict() for r in container.trace.records],
        "samples": samples,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} ({len(payload['records'])} records, {len(samples)} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

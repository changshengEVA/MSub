"""Tests for pure three-function (P, kappa, U) dynamics formulas and earliest-crossing solver."""
from __future__ import annotations

import math
import random

from msub.contracts import SignalEnvelope, SignalKind
from msub.core import (
    DEFAULT_TAU_U_MS,
    P_MIN,
    ValveParams,
    find_next_crossing,
    kappa_at,
    presence,
    theta,
    urgency,
    vitality,
)


def _env(
    sid: str,
    *,
    onset: int = 0,
    p0: float = 0.9,
    u0: float = 0.5,
    tau_p: float = 10_000.0,
    tau_r: float = 3_000.0,
    kappa: float = 0.0,
    tau_kappa: float | None = None,
    tau_u: float | None = None,
    min_refire_ms: int = 0,
    anchor_id: str | None = None,
    stage_onset: int | None = None,
    fired: int = 0,
    last_fired: int | None = None,
) -> SignalEnvelope:
    return SignalEnvelope(
        signal_id=sid,
        source="probe",
        kind=SignalKind.CUSTOM,
        onset_ms=onset,
        p0=p0,
        u0=u0,
        tau_p_ms=tau_p,
        tau_r_ms=tau_r,
        kappa=kappa,
        tau_kappa_ms=tau_kappa,
        stage_onset_ms=stage_onset,
        payload={"text": sid},
        fired_count=fired,
        last_fired_ms=last_fired,
        tau_u_ms=tau_u,
        min_refire_interval_ms=min_refire_ms,
        anchor_id=anchor_id,
    )


def test_presence_kappa_and_urgency_formulas() -> None:
    # Off-stage signal has P(t) == 0.0; armed pulse decays over tau_u (1500ms default) in parallel with kappa recharge.
    e = _env("a", onset=100, p0=0.8, u0=0.6, tau_p=10_000, tau_r=2_000, kappa=0.5, tau_kappa=60_000)
    assert presence(e, 100) == 0.0
    assert presence(e, 1_000) == 0.0
    assert math.isclose(kappa_at(e, 100), 0.5)
    assert math.isclose(kappa_at(e, 60_100), 0.5 * math.exp(-1.0))
    assert math.isclose(urgency(e, 100), 0.6)
    expected_pulse_60s = 0.6 * math.exp(-60_000 / DEFAULT_TAU_U_MS)
    expected_rech_60s = kappa_at(e, 60_100) * (1.0 - math.exp(-60_000 / 2_000))
    assert math.isclose(urgency(e, 60_100), max(expected_pulse_60s, expected_rech_60s), rel_tol=1e-12)
    assert vitality(e, 100) == 0.6

    # On-stage activation & discharge at t = 1000ms.
    e.stage_onset_ms = 1_000
    e.fired_count = 1
    e.last_fired_ms = 1_000
    assert math.isclose(presence(e, 1_000), 0.8)
    assert math.isclose(presence(e, 11_000), 0.8 * math.exp(-1.0))
    assert urgency(e, 1_000) == 0.0
    expected_k = 0.5 * math.exp(-2_900 / 60_000)
    expected_u = expected_k * (1.0 - math.exp(-2_000 / 2_000))
    assert math.isclose(kappa_at(e, 3_000), expected_k, rel_tol=1e-12)
    assert math.isclose(urgency(e, 3_000), expected_u, rel_tol=1e-12)

    # Once kappa is closed to 0, urgency is identically 0 while on-stage presence remains.
    e.kappa = 0.0
    assert presence(e, 3_000) > 0.6
    assert kappa_at(e, 3_000) == 0.0
    assert urgency(e, 3_000) == 0.0

    # Long-horizon concern recharges cleanly even after on-stage P(t) has faded to ~0.
    drive = _env(
        "d1",
        onset=0,
        p0=0.85,
        u0=0.0,
        tau_p=30_000,
        tau_kappa=30 * 86_400_000,
        tau_r=5.5 * 3_600_000,
        kappa=0.22,
        stage_onset=0,
        last_fired=0,
    )
    t_5h = 5 * 3_600_000
    assert presence(drive, t_5h) < 1e-100
    assert urgency(drive, t_5h) > ValveParams().u_floor


def test_theta_no_self_suppression_and_cap() -> None:
    params = ValveParams(u_floor=0.12, beta=0.20, theta_max=0.78, p_min=P_MIN)
    envs = [
        _env("on1", p0=0.9, stage_onset=0),
        _env("on2", p0=0.9, stage_onset=0),
        _env("offstage", p0=0.9, u0=0.85, stage_onset=None),
        _env("long_off", p0=0.85, kappa=0.22, tau_kappa=30 * 86_400_000, stage_onset=None, last_fired=0),
    ]
    th, p_sum = theta(envs, 0, params)
    assert math.isclose(p_sum, 1.8)
    assert math.isclose(th, 0.12 + 0.20 * 1.8)

    # Overflow caps at theta_max.
    for i in range(10):
        envs.append(_env(f"extra{i}", p0=0.9, stage_onset=0))
    th_cap, _ = theta(envs, 0, params)
    assert math.isclose(th_cap, 0.78)


def test_crossing_none_without_candidates() -> None:
    params = ValveParams()
    envs = [
        _env("low_u0", u0=0.08, p0=0.9, kappa=0.0),
        _env("closed", p0=0.9, kappa=0.0, stage_onset=0, fired=1, last_fired=0),
        _env("weak_kap", p0=0.5, kappa=0.1, stage_onset=0, fired=1, last_fired=0),  # max=0.10 < 0.12
    ]
    assert find_next_crossing(envs, 100, params) is None


def test_crossing_matches_bruteforce_seeded() -> None:
    rng = random.Random(42)
    params = ValveParams()
    checked_found = 0

    for _ in range(30):
        envs: list[SignalEnvelope] = []
        n_items = rng.randint(1, 5)
        for i in range(n_items):
            fired = rng.choice([0, 1])
            on_stage = rng.choice([True, False]) if not fired else True
            envs.append(
                _env(
                    f"s{i}",
                    onset=0,
                    p0=rng.uniform(0.3, 1.0),
                    u0=rng.uniform(0.05, 0.65),
                    tau_p=rng.uniform(2_000, 40_000),
                    tau_r=rng.uniform(1_000, 8_000),
                    kappa=rng.uniform(0.0, 0.75) if fired else 0.0,
                    tau_kappa=rng.uniform(10_000, 60_000) if rng.random() < 0.5 else None,
                    stage_onset=0 if on_stage else None,
                    fired=fired,
                    last_fired=0 if fired else None,
                )
            )
        # Ensure we start below threshold at t=0 by adjusting only if needed via last_fired.
        th0, _ = theta(envs, 0, params)
        for e in envs:
            if urgency(e, 0) > th0:
                e.fired_count = 1
                e.last_fired_ms = 0

        found = find_next_crossing(envs, 0, params, max_horizon_ms=60_000)
        brute = None
        for t in range(1, 60_001, 10):
            th, _ = theta(envs, t, params)
            if max(urgency(e, t) for e in envs) > th:
                brute = t
                break

        if brute is not None:
            checked_found += 1
            assert found is not None, f"missed crossing near {brute}"
            assert found <= brute + 10, f"found={found} lagged brute={brute}"
            th_f, _ = theta(envs, found, params)
            assert max(urgency(e, found) for e in envs) > th_f
        elif found is not None:
            th_f, _ = theta(envs, found, params)
            assert max(urgency(e, found) for e in envs) > th_f

    assert checked_found >= 5


def test_v2_pre_ignition_pulse_expires_and_no_ghost_ignition() -> None:
    params = ValveParams()
    # One-shot kappa=0 pulse arrives while stage is busy (Theta=0.78).
    busy = [_env(f"b{i}", p0=1.0, tau_p=10_000.0, stage_onset=0) for i in range(4)]
    pulse = _env("echo", onset=0, p0=0.70, u0=0.65, tau_p=20_000.0, tau_u=1500.0, kappa=0.0)
    th0, _ = theta([*busy, pulse], 0, params)
    assert math.isclose(th0, 0.78)
    assert urgency(pulse, 0) < th0

    # 5s later (even if stage cooled to U_floor=0.12), pulse has decayed far below U_floor -> zero ghost!
    assert urgency(pulse, 5_000) < params.u_floor
    assert find_next_crossing([pulse], 5_000, params) is None


def test_v2_volition_brake_window_across_loads() -> None:
    params = ValveParams()
    scenarios = [
        ("empty", 0.0),
        ("dialog", 1.65),
        ("saturated", 4.0),
    ]
    for label, other_p in scenarios:
        envs = [
            _env(
                "vol",
                onset=0,
                p0=0.80,
                u0=0.82,
                tau_p=20_000.0,
                tau_r=402.5,
                kappa=0.98,
                tau_kappa=30_000.0,
                min_refire_ms=750,
                stage_onset=0,
                fired=1,
                last_fired=0,
            )
        ]
        n_full = int(other_p)
        rem = other_p - n_full
        for i in range(n_full):
            envs.append(_env(f"r{i}", p0=1.0, tau_p=20_000.0, stage_onset=0))
        if rem > 0:
            envs.append(_env("r_rem", p0=rem, tau_p=20_000.0, stage_onset=0))
        t_cross = find_next_crossing(envs, 0, params, max_horizon_ms=10_000)
        assert t_cross is not None, f"{label}: volition deadlocked"
        assert 850 <= t_cross <= 1_550, f"{label}: brake window {t_cross}ms out of [850, 1550]"
        assert t_cross > 750, f"{label}: shorter than LLMConflictJudge timeout"


def test_v2_strict_gt_theta_max_boundary() -> None:
    params = ValveParams(theta_max=0.78)
    busy = [_env(f"b{i}", p0=1.0, tau_p=100_000.0, stage_onset=0) for i in range(5)]
    eq_pulse = _env("eq", onset=0, p0=0.85, u0=0.78, tau_p=6_000.0, tau_u=1500.0)
    hi_pulse = _env("hi", onset=0, p0=0.85, u0=0.82, tau_p=6_000.0, tau_u=1500.0)
    th0, _ = theta(busy, 0, params)
    assert math.isclose(th0, 0.78)
    assert not (urgency(eq_pulse, 0) > th0)
    assert urgency(hi_pulse, 0) > th0
    assert find_next_crossing([*busy, eq_pulse], 0, params, max_horizon_ms=5_000) is None
    assert find_next_crossing([*busy, hi_pulse], 0, params, max_horizon_ms=5_000) == 1


def test_v2_crossing_finds_tau_u_and_abs_refractory_and_root_decay_breakpoints() -> None:
    params = ValveParams()
    # Companion on stage must NOT contribute to theta.
    root = _env("root", onset=0, p0=0.90, tau_p=6_000.0, stage_onset=0)
    companions = [
        _env(f"c{i}", onset=0, p0=0.90, u0=0.0, tau_p=20_000.0, anchor_id="root", stage_onset=0)
        for i in range(5)
    ]
    th_with, p_sum_with = theta([root, *companions], 0, params)
    th_only, p_sum_only = theta([root], 0, params)
    assert math.isclose(th_with, th_only)
    assert math.isclose(p_sum_with, p_sum_only)

    # Candidate with min_refire_interval_ms=800 must stay 0 before 800ms and cross after 800ms.
    cand = _env(
        "abs",
        onset=0,
        p0=0.8,
        u0=0.0,
        tau_p=20_000.0,
        tau_r=200.0,
        kappa=0.90,
        tau_kappa=30_000.0,
        min_refire_ms=800,
        stage_onset=0,
        fired=1,
        last_fired=0,
    )
    assert urgency(cand, 799) == 0.0
    assert urgency(cand, 800) == 0.0
    t_cross = find_next_crossing([cand], 0, params, max_horizon_ms=5_000)
    assert t_cross is not None and t_cross > 800
    assert urgency(cand, t_cross) > theta([cand], t_cross, params)[0]
    assert urgency(cand, t_cross - 1) <= theta([cand], t_cross - 1, params)[0]

"""Pure v2 (P, kappa, U) dynamics with pulse/WM lifetime split, absolute refractory, and coalition pooling."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

from msub.contracts.signals import SignalEnvelope

DYNAMICS_VERSION: int = 2
P_MIN: float = 0.02
DEFAULT_TAU_U_MS: float = 1500.0
_MAX_ANCHOR_HOPS: int = 4


@dataclass(frozen=True)
class ValveParams:
    """Stateless real-time threshold competition valve parameters."""

    u_floor: float = 0.12
    beta: float = 0.20
    theta_max: float = 0.78
    p_min: float = P_MIN


def eff_tau_kappa(env: SignalEnvelope) -> float:
    """Effective decay constant for off-stage tension kappa(t)."""
    return env.tau_p_ms if env.tau_kappa_ms is None else env.tau_kappa_ms


def eff_tau_u(env: SignalEnvelope) -> float:
    """Effective pre-ignition pulse decay constant tau_u_ms (decoupled from tau_p_ms)."""
    return DEFAULT_TAU_U_MS if env.tau_u_ms is None else env.tau_u_ms


def raw_presence(env: SignalEnvelope, t_ms: int) -> float:
    """Single-envelope on-stage working-memory trace P_raw(t) without anchor capping."""
    if env.stage_onset_ms is None or env.p0 <= 0.0:
        return 0.0
    dt = t_ms - env.stage_onset_ms
    if dt <= 0:
        return env.p0
    if env.tau_p_ms <= 0:
        return 0.0
    return env.p0 * math.exp(-dt / env.tau_p_ms)


def resolve_root_env(
    env: SignalEnvelope,
    env_map: Mapping[str, SignalEnvelope],
    *,
    max_hops: int = _MAX_ANCHOR_HOPS,
) -> SignalEnvelope | None:
    """Follow anchor_id up to the level-1 root envelope (None if broken or cyclic)."""
    cur = env
    visited: set[str] = {env.signal_id}
    hops = 0
    while cur.anchor_id is not None:
        if hops >= max_hops:
            return None
        aid = cur.anchor_id
        if aid in visited:
            return None
        nxt = env_map.get(aid)
        if nxt is None:
            return None
        visited.add(aid)
        cur = nxt
        hops += 1
    return cur


def presence(
    env: SignalEnvelope,
    t_ms: int,
    *,
    env_map: Mapping[str, SignalEnvelope] | None = None,
    p_min: float = P_MIN,
) -> float:
    """Effective on-stage working-memory trace P_i(t), capped by root anchor when anchored."""
    if env.stage_onset_ms is None:
        return 0.0
    p_raw = raw_presence(env, t_ms)
    if p_raw <= 0.0 or env.anchor_id is None or env_map is None:
        return p_raw
    root = resolve_root_env(env, env_map)
    if root is None:
        return 0.0
    p_root = raw_presence(root, t_ms)
    if p_root <= p_min:
        return 0.0
    return min(p_raw, p_root)


def kappa_at(env: SignalEnvelope, t_ms: int) -> float:
    """Off-stage unclosed tension ceiling kappa_i(t) decaying over tau_kappa_ms."""
    if env.kappa <= 0.0:
        return 0.0
    dt = t_ms - env.onset_ms
    if dt <= 0:
        return env.kappa
    tk = eff_tau_kappa(env)
    if tk <= 0:
        return 0.0
    return env.kappa * math.exp(-dt / tk)


def urgency(env: SignalEnvelope, t_ms: int) -> float:
    """Competition urgency U_i(t): parallel pulse/recharge pre-fire, abs-refractory post-fire."""
    if env.last_fired_ms is None:
        dt_onset = t_ms - env.onset_ms
        if env.u0 <= 0.0:
            u_pulse = 0.0
        elif dt_onset <= 0:
            u_pulse = env.u0
        else:
            tu = eff_tau_u(env)
            u_pulse = env.u0 * math.exp(-dt_onset / tu) if tu > 0.0 else 0.0

        kap = kappa_at(env, t_ms)
        if kap <= 0.0 or dt_onset <= 0:
            u_rech = 0.0
        elif env.tau_r_ms <= 0.0:
            u_rech = kap
        else:
            u_rech = kap * (1.0 - math.exp(-dt_onset / env.tau_r_ms))

        return max(u_pulse, u_rech)

    kap = kappa_at(env, t_ms)
    if kap <= 0.0:
        return 0.0
    t_abs = max(0, int(env.min_refire_interval_ms))
    dt_rec = (t_ms - env.last_fired_ms) - t_abs
    if dt_rec <= 0:
        return 0.0
    if env.tau_r_ms <= 0.0:
        return kap
    return kap * (1.0 - math.exp(-dt_rec / env.tau_r_ms))


def vitality(
    env: SignalEnvelope,
    t_ms: int,
    *,
    env_map: Mapping[str, SignalEnvelope] | None = None,
    p_min: float = P_MIN,
) -> float:
    """Overall envelope liveness combining effective P, unclosed kappa, armed U, and pending companion TTL."""
    p = presence(env, t_ms, env_map=env_map, p_min=p_min)
    k = kappa_at(env, t_ms)
    armed_u = urgency(env, t_ms) if env.last_fired_ms is None else 0.0
    pending_v = 0.0
    if env.stage_onset_ms is None and env.anchor_id is not None and env.p0 > p_min:
        dt = max(0, t_ms - env.onset_ms)
        tu = eff_tau_u(env)
        pending_v = env.p0 * math.exp(-dt / tu) if tu > 0.0 else 0.0
    return max(p, k, armed_u, pending_v)


def theta(
    envs: Sequence[SignalEnvelope],
    t_ms: int,
    params: ValveParams = ValveParams(),
) -> tuple[float, float]:
    """Compute instantaneous threshold Theta(t) using coalition pooling (level-1 roots only)."""
    stage_p_sum = 0.0
    for env in envs:
        if env.anchor_id is not None:
            continue
        p = raw_presence(env, t_ms)
        if p > params.p_min:
            stage_p_sum += p
    value = min(params.theta_max, params.u_floor + params.beta * stage_p_sum)
    return value, stage_p_sum


def _is_candidate(
    env: SignalEnvelope,
    t_now: int,
    params: ValveParams,
    env_map: Mapping[str, SignalEnvelope],
) -> bool:
    if vitality(env, t_now, env_map=env_map, p_min=params.p_min) <= params.p_min:
        return False
    if env.last_fired_ms is None:
        return urgency(env, t_now) > params.u_floor or kappa_at(env, t_now) > params.u_floor
    return kappa_at(env, t_now) > params.u_floor


def _candidate_bound_end_ms(env: SignalEnvelope, t_now: int, params: ValveParams, max_t: int) -> int:
    if params.u_floor <= 0.0:
        return max_t
    end_t = t_now
    if env.last_fired_ms is None:
        tu = eff_tau_u(env)
        if env.u0 > params.u_floor and tu > 0.0:
            t_pulse = env.onset_ms + tu * math.log(env.u0 / params.u_floor)
            end_t = max(end_t, int(math.ceil(t_pulse)))
    tk = eff_tau_kappa(env)
    if env.kappa > params.u_floor and tk > 0.0:
        t_kap = env.onset_ms + tk * math.log(env.kappa / params.u_floor)
        end_t = max(end_t, int(math.ceil(t_kap)))
    if end_t >= max_t:
        return max_t
    return max(t_now, end_t)


def _candidate_bound_at(env: SignalEnvelope, t_ms: int) -> float:
    if env.last_fired_ms is None:
        return max(urgency(env, t_ms), kappa_at(env, t_ms))
    return kappa_at(env, t_ms)


def _root_decay_ms(env: SignalEnvelope, p_min: float) -> int | None:
    if env.stage_onset_ms is None or env.p0 <= p_min or env.tau_p_ms <= 0.0 or p_min <= 0.0:
        return None
    t_fade = env.stage_onset_ms + env.tau_p_ms * math.log(env.p0 / p_min)
    return int(math.ceil(t_fade))


def find_next_crossing(
    envs: Sequence[SignalEnvelope],
    t_now: int,
    params: ValveParams = ValveParams(),
    max_horizon_ms: int = 7 * 86_400_000,
) -> int | None:
    """Find the earliest integer t > t_now where max_cand U(t) > Theta(t).

    Uses an adaptive step scan scaled to the shortest still-active timescale
    (including tau_u_ms, tau_r_ms, tau_kappa_ms, and root tau_p_ms) plus exact
    piecewise breakpoints (root p_min fade steps & absolute refractory releases),
    followed by integer bisection returning the smallest integer hi with gap(hi) > 0.
    """
    env_map = {env.signal_id: env for env in envs}
    candidates = [env for env in envs if _is_candidate(env, t_now, params, env_map)]
    if not candidates:
        return None

    max_t = t_now + max(1, int(max_horizon_ms))
    t_end = min(
        max_t,
        max(_candidate_bound_end_ms(env, t_now, params, max_t) for env in candidates),
    )
    if t_end <= t_now:
        return None

    stage_roots = [
        env
        for env in envs
        if env.anchor_id is None and raw_presence(env, t_now) > params.p_min
    ]

    def gap(t_ms: int) -> float:
        th, _ = theta(stage_roots, t_ms, params)
        best_u = 0.0
        for cand in candidates:
            u = urgency(cand, t_ms)
            if u > best_u:
                best_u = u
        return best_u - th

    # Fast check at immediate next millisecond.
    if gap(t_now + 1) > 0.0:
        return t_now + 1

    # Collect exact piecewise breakpoints strictly inside (t_now + 1, t_end].
    bp_set: set[int] = set()
    for s_env in stage_roots:
        t_fade = _root_decay_ms(s_env, params.p_min)
        if t_fade is not None:
            for cand_bp in (t_fade, t_fade + 1):
                if t_now + 1 < cand_bp <= t_end:
                    bp_set.add(cand_bp)
    for cand in candidates:
        if cand.last_fired_ms is not None and cand.min_refire_interval_ms > 0:
            t_rel = cand.last_fired_ms + int(cand.min_refire_interval_ms) + 1
            if t_now + 1 < t_rel <= t_end:
                bp_set.add(t_rel)
    breakpoints = sorted(bp_set)
    bp_idx = 0

    prev_t = t_now + 1
    t = prev_t
    while t < t_end:
        scales: list[float] = []
        for s_env in stage_roots:
            if s_env.tau_p_ms > 0.0 and raw_presence(s_env, t) > params.p_min:
                scales.append(s_env.tau_p_ms)
        for cand in candidates:
            if _candidate_bound_at(cand, t) <= params.u_floor or vitality(cand, t, env_map=env_map, p_min=params.p_min) <= params.p_min:
                continue
            if cand.last_fired_ms is None:
                tu = eff_tau_u(cand)
                if cand.u0 > params.u_floor and tu > 0.0:
                    dt_o = max(0, t - cand.onset_ms)
                    if cand.u0 * math.exp(-dt_o / tu) > params.u_floor:
                        scales.append(tu)
                if cand.kappa > 0.0:
                    tk = eff_tau_kappa(cand)
                    if tk > 0.0:
                        scales.append(tk)
                    if cand.tau_r_ms > 0.0 and (t - cand.onset_ms) <= 10.0 * cand.tau_r_ms:
                        scales.append(cand.tau_r_ms)
            else:
                tk = eff_tau_kappa(cand)
                if tk > 0.0:
                    scales.append(tk)
                t_abs_end = cand.last_fired_ms + max(0, int(cand.min_refire_interval_ms))
                if (
                    cand.tau_r_ms > 0.0
                    and t >= t_abs_end
                    and (t - t_abs_end) <= 10.0 * cand.tau_r_ms
                ):
                    scales.append(cand.tau_r_ms)

        if not scales:
            break
        step = max(1, int(0.05 * min(scales)))
        next_t = min(t_end, t + step)

        while bp_idx < len(breakpoints) and breakpoints[bp_idx] <= t:
            bp_idx += 1
        if bp_idx < len(breakpoints) and breakpoints[bp_idx] < next_t:
            next_t = breakpoints[bp_idx]

        if gap(next_t) > 0.0:
            lo = prev_t
            hi = next_t
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if gap(mid) > 0.0:
                    hi = mid
                else:
                    lo = mid
            return hi
        prev_t = next_t
        t = next_t

    return None

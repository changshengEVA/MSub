"""Unconscious infrastructure container kernel for MSub."""
from msub.core.clock_impl import RealTimeAsyncClock, VirtualClock
from msub.core.container import UnconsciousContainer
from msub.core.dynamics import (
    DEFAULT_TAU_U_MS,
    DYNAMICS_VERSION,
    P_MIN,
    ValveParams,
    eff_tau_kappa,
    eff_tau_u,
    find_next_crossing,
    kappa_at,
    presence,
    raw_presence,
    resolve_root_env,
    theta,
    urgency,
    vitality,
)
from msub.core.trace import TraceLog, TraceRecord
from msub.core.valve import CompetitionValve, StageSampler, ValveDecision
from msub.core.world_sync import WorldSyncCalibrator

__all__ = [
    "CompetitionValve",
    "DEFAULT_TAU_U_MS",
    "DYNAMICS_VERSION",
    "P_MIN",
    "RealTimeAsyncClock",
    "StageSampler",
    "TraceLog",
    "TraceRecord",
    "UnconsciousContainer",
    "ValveDecision",
    "ValveParams",
    "VirtualClock",
    "WorldSyncCalibrator",
    "eff_tau_kappa",
    "eff_tau_u",
    "find_next_crossing",
    "kappa_at",
    "presence",
    "raw_presence",
    "resolve_root_env",
    "theta",
    "urgency",
    "vitality",
]

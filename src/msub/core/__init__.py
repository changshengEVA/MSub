"""Unconscious infrastructure container kernel for MSub."""
from msub.core.clock_impl import RealTimeAsyncClock, VirtualClock
from msub.core.container import UnconsciousContainer
from msub.core.dynamics import (
    P_MIN,
    ValveParams,
    eff_tau_kappa,
    find_next_crossing,
    kappa_at,
    presence,
    theta,
    urgency,
    vitality,
)
from msub.core.trace import TraceLog, TraceRecord
from msub.core.valve import CompetitionValve, StageSampler, ValveDecision

__all__ = [
    "CompetitionValve",
    "P_MIN",
    "RealTimeAsyncClock",
    "StageSampler",
    "TraceLog",
    "TraceRecord",
    "UnconsciousContainer",
    "ValveDecision",
    "ValveParams",
    "VirtualClock",
    "eff_tau_kappa",
    "find_next_crossing",
    "kappa_at",
    "presence",
    "theta",
    "urgency",
    "vitality",
]

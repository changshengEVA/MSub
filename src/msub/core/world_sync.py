"""Passive non-predictive WorldSyncCalibrator (motor gating + short-term adaptation).

Strict invariant compliance:
- INV-2: Uses ctx.now_ms() only (zero naked wall-clock reads).
- INV-4: Pure closed-form arithmetic on incoming SENSORY_ONSET.u0; never mutates kappa
  and never emits synthetic future-prediction error signals.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import math

from msub.contracts.clock import RuntimeContext
from msub.contracts.signals import SignalEnvelope, SignalKind, StageItemSnapshot
from msub.core.dynamics import P_MIN


def _spoken_overlaps(spoken: str, incoming: str) -> bool:
    s = "".join(str(spoken or "").lower().split())
    t = "".join(str(incoming or "").lower().split())
    if not s or not t:
        return False
    if s == t:
        return True
    short, long_s = (s, t) if len(s) <= len(t) else (t, s)
    return len(short) >= 4 and short in long_s


class WorldSyncCalibrator:
    """Pre-valve passive calibrator: efference suppression + sensory habituation."""

    def __init__(
        self,
        *,
        tau_hab_ms: float = 8000.0,
        gamma_hab: float = 0.55,
        s_min: float = 0.15,
        gaze_suppression_alpha: float = 0.88,
        speech_suppression_alpha: float = 0.85,
        max_keys: int = 512,
    ) -> None:
        self.tau_hab_ms = max(1.0, float(tau_hab_ms))
        self.gamma_hab = max(0.0, min(1.0, float(gamma_hab)))
        self.s_min = max(0.0, min(1.0, float(s_min)))
        self.gaze_suppression_alpha = max(0.0, min(1.0, float(gaze_suppression_alpha)))
        self.speech_suppression_alpha = max(0.0, min(1.0, float(speech_suppression_alpha)))
        self.max_keys = max(1, int(max_keys))
        self._adaptation: OrderedDict[tuple[str, str], tuple[float, int]] = OrderedDict()

    def reset(self) -> None:
        self._adaptation.clear()

    def sensitivity_of(self, source: str, percept_key: str, now_ms: int) -> float:
        """Read-only preview of recovered sensitivity s(t) in [s_min, 1.0]."""
        entry = self._adaptation.get((str(source), str(percept_key)))
        if entry is None:
            return 1.0
        s_prev, last_ms = entry
        dt = max(0, int(now_ms) - int(last_ms))
        return 1.0 - (1.0 - s_prev) * math.exp(-dt / self.tau_hab_ms)

    def calibrate_onset_urgency(
        self,
        envelope: SignalEnvelope,
        current_stage: tuple[StageItemSnapshot, ...],
        ctx: RuntimeContext,
    ) -> float:
        u = max(0.0, min(1.0, float(envelope.u0)))
        payload = envelope.payload if isinstance(envelope.payload, Mapping) else {}

        # Never attenuate deliberate tool results or settled active-foveation frames.
        if str(payload.get("stimulus_kind") or "").strip().lower() == "tool":
            return u
        if bool(payload.get("foveated")):
            return u

        modality = str(payload.get("modality") or "").strip().lower()
        stim_kind = str(payload.get("stimulus_kind") or "").strip().lower()
        inc_text = str(payload.get("text") or "")

        # 1. Motor gating (reafference / efference copy suppression).
        for item in current_stage:
            if item.kind != SignalKind.EFFERENCE_COPY or item.presence_p <= P_MIN:
                continue
            item_payload = item.payload if isinstance(item.payload, Mapping) else {}
            if str(item_payload.get("tool") or "").strip().lower() == "gaze" and modality == "vision":
                u *= max(0.0, 1.0 - self.gaze_suppression_alpha * item.presence_p)
            spoken = str(item_payload.get("spoken_text") or "").strip()
            if spoken and stim_kind != "dialog" and _spoken_overlaps(spoken, inc_text):
                u *= max(0.0, 1.0 - self.speech_suppression_alpha * item.presence_p)

        # 2. Short-term sensory fatigue (habituation) per (source, percept_key).
        percept_key = str(payload.get("percept_key") or "").strip()
        if percept_key:
            key = (str(envelope.source), percept_key)
            now = int(ctx.now_ms())
            prev = self._adaptation.get(key)
            if prev is None:
                s_minus = 1.0
            else:
                s_prev, last_ms = prev
                dt = max(0, now - int(last_ms))
                s_minus = 1.0 - (1.0 - s_prev) * math.exp(-dt / self.tau_hab_ms)
            u *= s_minus
            s_next = max(self.s_min, s_minus * self.gamma_hab)
            self._adaptation[key] = (s_next, now)
            self._adaptation.move_to_end(key)
            while len(self._adaptation) > self.max_keys:
                self._adaptation.popitem(last=False)

        return max(0.0, min(1.0, u))

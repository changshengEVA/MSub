"""Text sensory subsystem converting textual events into SENSORY_ONSET envelopes.

Note: In v1, reafference prediction/cancellation for the agent's own speech output is NOT
wired here; ActionSubsystem maintains an EFFERENCE_COPY carrying spoken text, and full
reafference calibration belongs to v2 world_sync.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from msub.contracts.signals import SignalEnvelope, SignalKind
from msub.core.dynamics import P_MIN, vitality
from msub.subsystems.base import BaseSubsystem

_STIMULUS_KIND_DEFAULTS: dict[str, tuple[float, float]] = {
    "dialog": (0.85, 6000.0),
    "env": (0.62, 5000.0),
    "work": (0.80, 6000.0),
    "tool": (0.80, 6000.0),
    "system": (0.78, 6000.0),
    "other": (0.70, 6000.0),
}


class TextSensorySubsystem(BaseSubsystem):
    """Ingests textual stimuli and emits transient SENSORY_ONSET envelopes."""

    modality: str = "text"

    def __init__(self, name: str = "sensory_text", *, p_min: float = P_MIN) -> None:
        super().__init__(name, p_min=p_min)
        self._p_min = float(p_min)
        self._percept_index: dict[str, str] = {}

    def ingest(
        self,
        text: str,
        stimulus_kind: str = "dialog",
        *,
        origin: str | None = None,
        u0: float | None = None,
        p0: float = 0.9,
        tau_p_ms: float | None = None,
        percept_id: str | None = None,
        coalesce: bool = False,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> SignalEnvelope:
        default_u0, default_tau_p = _STIMULUS_KIND_DEFAULTS.get(
            stimulus_kind, _STIMULUS_KIND_DEFAULTS["other"]
        )
        eff_u0 = default_u0 if u0 is None else u0
        eff_tau_p = default_tau_p if tau_p_ms is None else tau_p_ms

        payload: dict[str, Any] = dict(extra_payload) if extra_payload else {}
        payload["text"] = str(text)
        payload["stimulus_kind"] = str(stimulus_kind)
        payload["modality"] = self.modality

        clean_origin = str(origin).strip().lower() if origin is not None else ""
        if clean_origin:
            payload["origin"] = clean_origin

        clean_pid = str(percept_id).strip() if percept_id is not None else ""
        if clean_pid:
            payload["percept_id"] = clean_pid

        if coalesce and clean_pid:
            existing_id = self._percept_index.get(clean_pid)
            if existing_id:
                env = self._store.get(existing_id)
                now = self.ctx.now_ms()
                if (
                    env is not None
                    and vitality(env, now) > self._p_min
                    and env.fired_count == 0
                    and env.last_fired_ms is None
                ):
                    env.payload = dict(payload)
                    env.onset_ms = now
                    env.p0 = max(0.0, min(1.0, float(p0)))
                    env.u0 = max(0.0, min(1.0, float(eff_u0)))
                    env.tau_p_ms = float(eff_tau_p)
                    self.ctx.notify_signal_changed()
                    return env
                self._percept_index.pop(clean_pid, None)

        env = self.emit(
            SignalKind.SENSORY_ONSET,
            payload,
            p0=p0,
            u0=eff_u0,
            tau_p_ms=eff_tau_p,
            tau_r_ms=1000.0,
            kappa=0.0,
        )
        if coalesce and clean_pid:
            self._percept_index[clean_pid] = env.signal_id
        return env

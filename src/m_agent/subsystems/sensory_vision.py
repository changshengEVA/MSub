"""Visual sensory subsystem placeholder (standalone peer subsystem).

Visual perception is registered as an independent peer subsystem so future
change-edge detection, image/screen understanding, and VLM transduction can
evolve here without modifying UnconsciousContainer or TextSensorySubsystem.
Static unchanged background must NOT continuously emit high-P envelopes.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from m_agent.contracts.signals import SignalEnvelope, SignalKind
from m_agent.subsystems.base import BaseSubsystem


class VisualSensorySubsystem(BaseSubsystem):
    """Minimal baseline peer subsystem for visual change-edge stimuli."""

    modality: str = "vision"

    def __init__(self, name: str = "sensory_vision") -> None:
        super().__init__(name)

    def ingest(
        self,
        description: str,
        *,
        channel: str = "env",
        origin: str | None = None,
        u0: float = 0.72,
        p0: float = 0.88,
        tau_p_ms: float = 6000.0,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> SignalEnvelope:
        payload: dict[str, Any] = dict(extra_payload) if extra_payload else {}
        payload["text"] = str(description)
        payload["channel"] = str(channel)
        payload["modality"] = self.modality

        clean_origin = str(origin).strip().lower() if origin is not None else ""
        if clean_origin:
            payload["origin"] = clean_origin

        return self.emit(
            SignalKind.SENSORY_ONSET,
            payload,
            p0=p0,
            u0=u0,
            tau_p_ms=tau_p_ms,
            tau_r_ms=1000.0,
            kappa=0.0,
        )

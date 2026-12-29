"""Auditory sensory subsystem placeholder (standalone peer subsystem).

Auditory perception is registered as an independent peer subsystem so future
VAD onset gating, streaming ASR, and paralinguistic prosody can evolve here
without modifying UnconsciousContainer or TextSensorySubsystem.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from msub.contracts.signals import SignalEnvelope, SignalKind
from msub.subsystems.base import BaseSubsystem


class AuditorySensorySubsystem(BaseSubsystem):
    """Minimal baseline peer subsystem for auditory / speech stimuli."""

    modality: str = "audio"

    def __init__(self, name: str = "sensory_audio") -> None:
        super().__init__(name)

    def ingest(
        self,
        text: str,
        *,
        stimulus_kind: str = "dialog",
        origin: str | None = None,
        emotion_hint: str | None = None,
        u0: float = 0.85,
        p0: float = 0.90,
        tau_p_ms: float = 6000.0,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> SignalEnvelope:
        payload: dict[str, Any] = dict(extra_payload) if extra_payload else {}
        payload["text"] = str(text)
        payload["stimulus_kind"] = str(stimulus_kind)
        payload["modality"] = self.modality

        clean_origin = str(origin).strip().lower() if origin is not None else ""
        if clean_origin:
            payload["origin"] = clean_origin

        clean_emotion = str(emotion_hint).strip().lower() if emotion_hint is not None else ""
        if clean_emotion:
            payload["emotion_hint"] = clean_emotion

        return self.emit(
            SignalKind.SENSORY_ONSET,
            payload,
            p0=p0,
            u0=u0,
            tau_p_ms=tau_p_ms,
            tau_r_ms=1000.0,
            kappa=0.0,
        )

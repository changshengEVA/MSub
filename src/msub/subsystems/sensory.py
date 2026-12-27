"""Sensory subsystem re-exports preserving ``SensorySubsystem`` compatibility alias."""
from __future__ import annotations

from msub.subsystems.sensory_audio import AuditorySensorySubsystem
from msub.subsystems.sensory_text import TextSensorySubsystem
from msub.subsystems.sensory_vision import VisualSensorySubsystem

SensorySubsystem = TextSensorySubsystem

__all__ = [
    "AuditorySensorySubsystem",
    "SensorySubsystem",
    "TextSensorySubsystem",
    "VisualSensorySubsystem",
]

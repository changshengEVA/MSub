"""Sensory subsystem re-exports preserving ``SensorySubsystem`` compatibility alias."""
from __future__ import annotations

from m_agent.subsystems.sensory_audio import AuditorySensorySubsystem
from m_agent.subsystems.sensory_text import TextSensorySubsystem
from m_agent.subsystems.sensory_vision import VisualSensorySubsystem

SensorySubsystem = TextSensorySubsystem

__all__ = [
    "AuditorySensorySubsystem",
    "SensorySubsystem",
    "TextSensorySubsystem",
    "VisualSensorySubsystem",
]

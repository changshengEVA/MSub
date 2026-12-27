"""In-stage streaming consciousness subsystem package."""
from msub.subsystems.consciousness.backends import (
    ConsciousnessBackend,
    RecordingBackend,
    TemplateBackend,
)
from msub.subsystems.consciousness.clause_parser import Clause, ClauseParser
from msub.subsystems.consciousness.context_pruner import (
    SYSTEM_PROMPT,
    ContextPruner,
    GenerationRequest,
    build_system_prompt,
)
from msub.subsystems.consciousness.stream_engine import ConsciousnessSubsystem
from msub.subsystems.consciousness.working_memory import (
    WorkingMemoryBuffer,
    WorkingMemoryItem,
    format_relative_age,
    is_low_info_placeholder,
)

__all__ = [
    "Clause",
    "ClauseParser",
    "ConsciousnessBackend",
    "ConsciousnessSubsystem",
    "ContextPruner",
    "GenerationRequest",
    "RecordingBackend",
    "SYSTEM_PROMPT",
    "TemplateBackend",
    "WorkingMemoryBuffer",
    "WorkingMemoryItem",
    "build_system_prompt",
    "format_relative_age",
    "is_low_info_placeholder",
]

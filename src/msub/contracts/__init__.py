"""Zero-dependency core data contracts and subsystem protocols for MSub."""
from msub.contracts.clock import CancelHandle, RuntimeContext
from msub.contracts.media import (
    DEFAULT_PERCEPT_REGISTRY,
    MediaArtifact,
    PerceptRegistry,
    VectorArtifact,
    cosine_similarity,
)
from msub.contracts.signals import (
    BroadcastPacket,
    SignalEnvelope,
    SignalKind,
    StageItemSnapshot,
)
from msub.contracts.subsystem import (
    IdentityCalibrator,
    PreValveCalibrator,
    StreamingReasoning,
    Subsystem,
)

__all__ = [
    "BroadcastPacket",
    "CancelHandle",
    "DEFAULT_PERCEPT_REGISTRY",
    "IdentityCalibrator",
    "MediaArtifact",
    "PerceptRegistry",
    "PreValveCalibrator",
    "RuntimeContext",
    "SignalEnvelope",
    "SignalKind",
    "StageItemSnapshot",
    "StreamingReasoning",
    "Subsystem",
    "VectorArtifact",
    "cosine_similarity",
]

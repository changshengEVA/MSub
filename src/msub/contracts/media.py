"""Immutable multimodal media and embedding vector artifact registry.

Keeps raw image data URIs and high-dimensional float vectors outside SignalEnvelope
payloads so TraceLog and JSONL archives stay lightweight and deterministic.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import threading


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity safely between two equal-length float vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    val = dot / denom
    return val if math.isfinite(val) else 0.0


@dataclass(frozen=True)
class MediaArtifact:
    """Immutable image artifact stored out-of-band from SignalEnvelope payloads."""

    media_id: str
    data_uri: str
    mime_type: str = "image/png"
    width: int = 0
    height: int = 0
    role: str = "overview"
    label: str = ""


@dataclass(frozen=True)
class VectorArtifact:
    """Immutable shared-space embedding vector stored out-of-band from trace logs."""

    vector_id: str
    values: tuple[float, ...]
    label: str = ""


class PerceptRegistry:
    """Thread-safe bounded LRU store for media frames and shared-space vectors."""

    def __init__(self, *, max_media: int = 256, max_vectors: int = 1024) -> None:
        self._max_media = max(1, int(max_media))
        self._max_vectors = max(1, int(max_vectors))
        self._lock = threading.Lock()
        self._media_seq = 0
        self._vec_seq = 0
        self._media: OrderedDict[str, MediaArtifact] = OrderedDict()
        self._vectors: OrderedDict[str, VectorArtifact] = OrderedDict()

    def register_media(
        self,
        data_uri: str,
        *,
        mime_type: str = "image/png",
        width: int = 0,
        height: int = 0,
        role: str = "overview",
        label: str = "",
        media_id: str | None = None,
    ) -> str:
        clean_uri = str(data_uri or "").strip()
        if not clean_uri:
            raise ValueError("data_uri must be non-empty")
        with self._lock:
            if media_id:
                mid = str(media_id).strip()
            else:
                self._media_seq += 1
                mid = f"media:{self._media_seq}"
            art = MediaArtifact(
                media_id=mid,
                data_uri=clean_uri,
                mime_type=str(mime_type or "image/png"),
                width=max(0, int(width)),
                height=max(0, int(height)),
                role=str(role or "overview"),
                label=str(label or ""),
            )
            self._media[mid] = art
            self._media.move_to_end(mid)
            while len(self._media) > self._max_media:
                self._media.popitem(last=False)
            return mid

    def get_media(self, media_id: str | None) -> MediaArtifact | None:
        if not media_id:
            return None
        with self._lock:
            art = self._media.get(str(media_id))
            if art is not None:
                self._media.move_to_end(art.media_id)
            return art

    def register_vector(
        self,
        values: Sequence[float],
        *,
        label: str = "",
        vector_id: str | None = None,
    ) -> str:
        tup = tuple(float(v) for v in values)
        if not tup or any(not math.isfinite(v) for v in tup):
            raise ValueError("vector values must be non-empty and finite")
        with self._lock:
            if vector_id:
                vid = str(vector_id).strip()
            else:
                self._vec_seq += 1
                vid = f"vec:{self._vec_seq}"
            art = VectorArtifact(vector_id=vid, values=tup, label=str(label or ""))
            self._vectors[vid] = art
            self._vectors.move_to_end(vid)
            while len(self._vectors) > self._max_vectors:
                self._vectors.popitem(last=False)
            return vid

    def get_vector(self, vector_id: str | None) -> tuple[float, ...] | None:
        if not vector_id:
            return None
        with self._lock:
            art = self._vectors.get(str(vector_id))
            if art is not None:
                self._vectors.move_to_end(art.vector_id)
                return art.values
            return None

    def clear(self) -> None:
        with self._lock:
            self._media.clear()
            self._vectors.clear()


DEFAULT_PERCEPT_REGISTRY = PerceptRegistry()

"""Structured episodic event storage with pure-fact embeddings, margin stats, and v1 JSONL compatibility."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import statistics
from typing import Any, Protocol

_LEADING_TAG_RE = re.compile(r"^[（(][^）)]{1,28}[）)]\s*")
_NON_WORD_RE = re.compile(r"[\s，。！？、；：:\"'“”‘’（）()\[\]{}<>『』,.!?;\\/\-—…·]+")

DEFAULT_STABILITY_MS = 24 * 3_600_000.0
SEEDED_STABILITY_MS = 7 * 24 * 3_600_000.0
MAX_STABILITY_MS = 30 * 24 * 3_600_000.0
RETENTION_FLOOR = 0.05
_REINFORCE_FACTOR = 1.35
_KEYWORD_MERGE_THRESHOLD = 0.85
_EMBEDDING_MERGE_THRESHOLD = 0.88


def _normalize_text(text: str) -> str:
    s = _LEADING_TAG_RE.sub("", str(text or "").strip())
    s = _NON_WORD_RE.sub("", s).lower()
    return s


def _char_bigrams(text: str) -> set[str]:
    norm = _normalize_text(text)
    if not norm:
        return set()
    if len(norm) == 1:
        return {norm}
    return {norm[i : i + 2] for i in range(len(norm) - 1)}


def _bigram_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def _cosine(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return dot / denom


def _retention(last_active_ms: int, stability_ms: float, now_ms: int | None) -> float:
    if now_ms is None:
        return 1.0
    if stability_ms <= 0.0:
        return 0.0
    dt = max(0.0, float(now_ms) - float(last_active_ms))
    return math.exp(-dt / stability_ms)


def _merge_unique(existing: list[str], incoming: Sequence[str], *, limit: int = 24) -> list[str]:
    merged = list(dict.fromkeys([*(str(x) for x in existing if x), *(str(x) for x in incoming if x)]))
    return merged[-limit:]


def _compute_margin(all_scores: list[float]) -> tuple[float, float, float]:
    """Return (top1_score, background_median, margin)."""
    if not all_scores:
        return 0.0, 0.0, 0.0
    ordered = sorted(all_scores, reverse=True)
    top1 = float(ordered[0])
    if len(ordered) == 1:
        return top1, 0.0, top1
    median = float(statistics.median(ordered[1:]))
    return top1, median, top1 - median


@dataclass
class EpisodicEvent:
    """Single third-person objective episodic event stored separately from the entity graph."""

    event_id: str
    created_ms: int
    fact: str
    channel: str = ""
    entities: list[str] = field(default_factory=list)
    tone: str = ""
    embedding: list[float] = field(default_factory=list)
    stability_ms: float = DEFAULT_STABILITY_MS
    last_active_ms: int = 0
    reinforce_count: int = 1
    seeded: bool = False
    archive_id: str | None = None
    source_signal_ids: list[str] = field(default_factory=list)
    _preloaded: bool = False

    def __post_init__(self) -> None:
        if self.last_active_ms == 0 and self.created_ms:
            self.last_active_ms = int(self.created_ms)

    def to_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "event_id": self.event_id,
            "created_ms": int(self.created_ms),
            "last_active_ms": int(self.last_active_ms),
            "stability_ms": float(self.stability_ms),
            "reinforce_count": int(self.reinforce_count),
            "seeded": bool(self.seeded),
            "channel": self.channel,
            "entities": list(self.entities),
            "tone": self.tone,
            "source_signal_ids": list(self.source_signal_ids),
        }
        if self.archive_id:
            meta["archive_id"] = self.archive_id
        if self._preloaded:
            meta["_preloaded"] = True
        return meta

    def to_disk_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "created_ms": int(self.created_ms),
            "channel": self.channel,
            "entities": list(self.entities),
            "fact": self.fact,
            "tone": self.tone,
            "embedding": [float(v) for v in self.embedding],
            "stability_ms": float(self.stability_ms),
            "last_active_ms": int(self.last_active_ms),
            "reinforce_count": int(self.reinforce_count),
            "seeded": bool(self.seeded),
            "archive_id": self.archive_id,
            "source_signal_ids": list(self.source_signal_ids),
        }


def _reinforce_event(
    ev: EpisodicEvent,
    *,
    now_ms: int | None = None,
    incoming_created_ms: int | None = None,
    incoming_entities: Sequence[str] = (),
    incoming_signal_ids: Sequence[str] = (),
    incoming_archive_id: str | None = None,
    incoming_seeded: bool = False,
    incoming_channel: str = "",
    incoming_tone: str = "",
) -> None:
    if now_ms is not None:
        ev.last_active_ms = max(ev.last_active_ms, int(now_ms))
    elif incoming_created_ms is not None:
        ev.last_active_ms = max(ev.last_active_ms, int(incoming_created_ms))
    ev.stability_ms = float(min(MAX_STABILITY_MS, max(1.0, ev.stability_ms) * _REINFORCE_FACTOR))
    ev.reinforce_count = int(ev.reinforce_count) + 1
    if incoming_seeded:
        ev.seeded = True
    if incoming_archive_id and not ev.archive_id:
        ev.archive_id = incoming_archive_id
    if incoming_channel and not ev.channel:
        ev.channel = incoming_channel
    if incoming_tone and not ev.tone:
        ev.tone = incoming_tone
    if incoming_entities:
        ev.entities = _merge_unique(ev.entities, incoming_entities, limit=24)
    if incoming_signal_ids:
        ev.source_signal_ids = _merge_unique(ev.source_signal_ids, incoming_signal_ids, limit=24)


@dataclass(frozen=True)
class MemoryHit:
    """Single retrieved episodic memory entry with similarity score."""

    entry_id: str
    text: str
    score: float
    meta: dict[str, Any]
    event: EpisodicEvent | None = None


@dataclass(frozen=True)
class EpisodicSearchOutcome:
    """Retrieval results accompanied by active-pool distribution stats for margin gating."""

    hits: list[MemoryHit]
    pool_size: int
    top1_score: float
    background_median: float
    margin: float


class MemoryStore(Protocol):
    """Storage backend protocol for asynchronous episodic memory retrieval."""

    default_threshold: float

    async def add(self, text: str, meta: dict[str, Any] | None = None) -> str: ...

    async def search(self, text: str, k: int = 5) -> list[MemoryHit]: ...


def _event_from_args(
    event_id: str,
    fact: str,
    meta: dict[str, Any] | None,
    *,
    channel: str = "",
    entities: Sequence[str] = (),
    tone: str = "",
    embedding: Sequence[float] = (),
) -> EpisodicEvent:
    m = dict(meta or {})
    created_raw = m.get("created_ms", 0)
    created_ms = int(created_raw) if isinstance(created_raw, (int, float)) else 0
    last_raw = m.get("last_active_ms", created_ms)
    last_active_ms = int(last_raw) if isinstance(last_raw, (int, float)) else created_ms
    seeded = bool(m.get("seeded", False))
    stab_default = SEEDED_STABILITY_MS if seeded else DEFAULT_STABILITY_MS
    stab_raw = m.get("stability_ms", stab_default)
    stability_ms = float(stab_raw) if isinstance(stab_raw, (int, float)) else float(stab_default)
    rc_raw = m.get("reinforce_count", 1)
    reinforce_count = max(1, int(rc_raw)) if isinstance(rc_raw, (int, float)) else 1
    eff_ch = str(channel or m.get("channel") or "").strip().lower()
    eff_tone = str(tone or m.get("tone") or "").strip()
    raw_ents = entities if entities else (m.get("entities") or ())
    eff_ents = list(dict.fromkeys(str(e).strip() for e in raw_ents if str(e).strip()))
    raw_sids = m.get("source_signal_ids") or ()
    eff_sids = list(dict.fromkeys(str(s).strip() for s in raw_sids if str(s).strip()))
    if m.get("source_signal_id"):
        eff_sids = _merge_unique(eff_sids, [str(m["source_signal_id"])], limit=24)
    arc_id = str(m.get("archive_id")).strip() if m.get("archive_id") else None
    return EpisodicEvent(
        event_id=event_id,
        created_ms=created_ms,
        fact=str(fact).strip(),
        channel=eff_ch,
        entities=eff_ents,
        tone=eff_tone,
        embedding=[float(v) for v in embedding],
        stability_ms=stability_ms,
        last_active_ms=last_active_ms,
        reinforce_count=reinforce_count,
        seeded=seeded,
        archive_id=arc_id,
        source_signal_ids=eff_sids,
        _preloaded=bool(m.get("_preloaded", False)),
    )


class KeywordMemoryStore:
    """Deterministic char-bigram Jaccard episodic store (zero real I/O, VirtualClock-safe)."""

    default_threshold: float = 0.25
    default_min_margin: float = 0.06

    def __init__(self, *, merge_threshold: float = _KEYWORD_MERGE_THRESHOLD) -> None:
        self._seq: int = 0
        self._merge_threshold = float(merge_threshold)
        self._events: list[tuple[EpisodicEvent, set[str]]] = []

    @property
    def _entries(self) -> list[tuple[str, str, set[str], dict[str, Any]]]:
        """Backward-compatible read view matching legacy tuple layout."""
        return [(ev.event_id, ev.fact, grams, ev.to_meta()) for ev, grams in self._events]

    def known_texts(self) -> set[str]:
        return {ev.fact for ev, _ in self._events}

    def get_event(self, event_id: str) -> EpisodicEvent | None:
        for ev, _ in self._events:
            if ev.event_id == event_id:
                return ev
        return None

    def list_events(self, now_ms: int | None = None) -> list[EpisodicEvent]:
        self._evict_expired(now_ms)
        return [ev for ev, _ in self._events]

    def _evict_expired(self, now_ms: int | None) -> int:
        if now_ms is None or not self._events:
            return 0
        before = len(self._events)
        self._events = [
            row
            for row in self._events
            if row[0].seeded or _retention(row[0].last_active_ms, row[0].stability_ms, now_ms) >= RETENTION_FLOOR
        ]
        return before - len(self._events)

    def touch(self, entry_id: str, now_ms: int) -> bool:
        for ev, _ in self._events:
            if ev.event_id == entry_id:
                _reinforce_event(ev, now_ms=now_ms)
                return True
        return False

    async def add_event(
        self,
        fact: str,
        *,
        created_ms: int = 0,
        channel: str = "",
        entities: Sequence[str] = (),
        tone: str = "",
        archive_id: str | None = None,
        source_signal_ids: Sequence[str] = (),
        seeded: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> str:
        clean = str(fact).strip()
        if not clean:
            return ""
        merged_meta = dict(meta or {})
        merged_meta.setdefault("created_ms", int(created_ms))
        if archive_id:
            merged_meta["archive_id"] = archive_id
        if source_signal_ids:
            merged_meta["source_signal_ids"] = list(source_signal_ids)
        if seeded:
            merged_meta["seeded"] = True
        merged_meta["channel"] = channel or merged_meta.get("channel", "")
        merged_meta["tone"] = tone or merged_meta.get("tone", "")
        if entities:
            merged_meta["entities"] = list(entities)
        return await self.add(clean, merged_meta)

    async def add(self, text: str, meta: dict[str, Any] | None = None) -> str:
        clean = str(text).strip()
        norm = _normalize_text(clean)
        grams = _char_bigrams(clean)
        cand = _event_from_args("", clean, meta)

        best_idx = -1
        best_sim = -1.0
        for idx, (ev, e_grams) in enumerate(self._events):
            if norm and _normalize_text(ev.fact) == norm:
                best_idx = idx
                best_sim = 1.0
                break
            sim = _bigram_jaccard(grams, e_grams)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= self._merge_threshold:
            ev, _ = self._events[best_idx]
            _reinforce_event(
                ev,
                incoming_created_ms=cand.created_ms or None,
                incoming_entities=cand.entities,
                incoming_signal_ids=cand.source_signal_ids,
                incoming_archive_id=cand.archive_id,
                incoming_seeded=cand.seeded,
                incoming_channel=cand.channel,
                incoming_tone=cand.tone,
            )
            return ev.event_id

        self._seq += 1
        eid = f"mem:{self._seq}"
        cand.event_id = eid
        self._events.append((cand, grams))
        return eid

    async def search_with_stats(
        self,
        query: str,
        *,
        k: int = 5,
        now_ms: int | None = None,
        entity_ids: Sequence[str] = (),
        entity_boost: float = 0.08,
    ) -> EpisodicSearchOutcome:
        self._evict_expired(now_ms)
        pool_size = len(self._events)
        q_grams = _char_bigrams(query)
        if not q_grams or pool_size == 0:
            return EpisodicSearchOutcome([], pool_size, 0.0, 0.0, 0.0)

        ent_set = {str(e).strip().lower() for e in entity_ids if str(e).strip()}
        all_scores: list[float] = []
        hits: list[MemoryHit] = []
        for ev, e_grams in self._events:
            base = _bigram_jaccard(q_grams, e_grams)
            boost = 0.0
            if ent_set and ev.entities:
                ev_ents = {str(e).strip().lower() for e in ev.entities}
                if ent_set & ev_ents:
                    boost = float(entity_boost)
            score = min(1.0, base + boost) if base > 0.0 or boost > 0.0 else 0.0
            all_scores.append(score)
            if score <= 0.0:
                continue
            hits.append(MemoryHit(entry_id=ev.event_id, text=ev.fact, score=score, meta=ev.to_meta(), event=ev))

        top1, median, margin = _compute_margin(all_scores)
        hits.sort(key=lambda h: (-h.score, h.entry_id))
        return EpisodicSearchOutcome(
            hits=hits[: max(1, int(k))],
            pool_size=pool_size,
            top1_score=top1,
            background_median=median,
            margin=margin,
        )

    async def search(self, text: str, k: int = 5, *, now_ms: int | None = None) -> list[MemoryHit]:
        return (await self.search_with_stats(text, k=k, now_ms=now_ms)).hits


class EmbeddingMemoryStore:
    """Vector episodic store embedding ONLY clean ``fact`` strings with v1 JSONL migration."""

    default_threshold: float = 0.56
    default_min_margin: float = 0.08

    def __init__(
        self,
        client: Any,
        path: str | Path = "data/memory/entries.jsonl",
        *,
        merge_threshold: float = _EMBEDDING_MERGE_THRESHOLD,
    ) -> None:
        self._client = client
        self._path = Path(path)
        self._merge_threshold = float(merge_threshold)
        self._seq: int = 0
        self._events: list[EpisodicEvent] = []
        self._query_cache: dict[str, list[float]] = {}
        self._load()

    @property
    def _entries(self) -> list[tuple[str, str, list[float], dict[str, Any]]]:
        """Backward-compatible read view matching legacy tuple layout."""
        return [(ev.event_id, ev.fact, ev.embedding, ev.to_meta()) for ev in self._events]

    def known_texts(self) -> set[str]:
        return {ev.fact for ev in self._events}

    def get_event(self, event_id: str) -> EpisodicEvent | None:
        for ev in self._events:
            if ev.event_id == event_id:
                return ev
        return None

    def list_events(self, now_ms: int | None = None) -> list[EpisodicEvent]:
        if self._evict_expired(now_ms):
            self._rewrite_disk()
        return list(self._events)

    def _evict_expired(self, now_ms: int | None) -> int:
        if now_ms is None or not self._events:
            return 0
        before = len(self._events)
        self._events = [
            ev
            for ev in self._events
            if ev.seeded or _retention(ev.last_active_ms, ev.stability_ms, now_ms) >= RETENTION_FLOOR
        ]
        return before - len(self._events)

    def touch(self, entry_id: str, now_ms: int) -> bool:
        for ev in self._events:
            if ev.event_id == entry_id:
                _reinforce_event(ev, now_ms=now_ms)
                self._rewrite_disk()
                return True
        return False

    def _load(self) -> None:
        if not self._path.is_file():
            return
        with self._path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                vec = row.get("embedding")
                if not isinstance(vec, list):
                    continue

                # Smoothly load both v2 structured rows and legacy v1 {"entry_id", "text", "meta"} rows.
                if "fact" in row or "event_id" in row:
                    eid = str(row.get("event_id") or row.get("entry_id") or "").strip()
                    fact = str(row.get("fact") or row.get("text") or "").strip()
                    if not eid or not fact:
                        continue
                    ev = EpisodicEvent(
                        event_id=eid,
                        created_ms=int(row.get("created_ms", 0)),
                        fact=fact,
                        channel=str(row.get("channel") or "").strip().lower(),
                        entities=[str(e) for e in (row.get("entities") or ()) if str(e).strip()],
                        tone=str(row.get("tone") or "").strip(),
                        embedding=[float(v) for v in vec],
                        stability_ms=float(row.get("stability_ms", DEFAULT_STABILITY_MS)),
                        last_active_ms=int(row.get("last_active_ms", row.get("created_ms", 0))),
                        reinforce_count=max(1, int(row.get("reinforce_count", 1))),
                        seeded=bool(row.get("seeded", False)),
                        archive_id=str(row["archive_id"]).strip() if row.get("archive_id") else None,
                        source_signal_ids=[
                            str(s) for s in (row.get("source_signal_ids") or ()) if str(s).strip()
                        ],
                        _preloaded=True,
                    )
                else:
                    eid = str(row.get("entry_id") or "").strip()
                    fact = str(row.get("text") or "").strip()
                    raw_meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
                    if not eid or not fact:
                        continue
                    raw_meta = {**raw_meta, "_preloaded": True}
                    ev = _event_from_args(eid, fact, raw_meta, channel="", entities=[], embedding=vec)

                self._events.append(ev)
                m = re.search(r"(\d+)$", eid)
                if m:
                    self._seq = max(self._seq, int(m.group(1)))

    def _append_disk(self, ev: EpisodicEvent) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev.to_disk_dict(), ensure_ascii=False, allow_nan=False) + "\n")

    def _rewrite_disk(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(self._path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for ev in self._events:
                fh.write(json.dumps(ev.to_disk_dict(), ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(tmp_path, self._path)

    async def _embed_one(self, text: str) -> list[float]:
        cached = self._query_cache.get(text)
        if cached is not None:
            return cached
        vectors = await self._client.embed([text])
        vec = [float(v) for v in vectors[0]]
        if len(self._query_cache) > 256:
            self._query_cache.pop(next(iter(self._query_cache)))
        self._query_cache[text] = vec
        return vec

    async def add_event(
        self,
        fact: str,
        *,
        created_ms: int = 0,
        channel: str = "",
        entities: Sequence[str] = (),
        tone: str = "",
        archive_id: str | None = None,
        source_signal_ids: Sequence[str] = (),
        seeded: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> str:
        clean = str(fact).strip()
        if not clean:
            return ""
        merged_meta = dict(meta or {})
        merged_meta.setdefault("created_ms", int(created_ms))
        if archive_id:
            merged_meta["archive_id"] = archive_id
        if source_signal_ids:
            merged_meta["source_signal_ids"] = list(source_signal_ids)
        if seeded:
            merged_meta["seeded"] = True
        merged_meta["channel"] = channel or merged_meta.get("channel", "")
        merged_meta["tone"] = tone or merged_meta.get("tone", "")
        if entities:
            merged_meta["entities"] = list(entities)
        return await self.add(clean, merged_meta)

    async def add(self, text: str, meta: dict[str, Any] | None = None) -> str:
        clean_fact = str(text).strip()
        # Embed ONLY the clean objective fact string.
        vec = await self._embed_one(clean_fact)
        cand = _event_from_args("", clean_fact, meta, embedding=vec)

        best_idx = -1
        best_sim = -1.0
        for idx, ev in enumerate(self._events):
            if len(ev.embedding) != len(vec):
                continue
            sim = _cosine(vec, ev.embedding)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= self._merge_threshold:
            ev = self._events[best_idx]
            _reinforce_event(
                ev,
                incoming_created_ms=cand.created_ms or None,
                incoming_entities=cand.entities,
                incoming_signal_ids=cand.source_signal_ids,
                incoming_archive_id=cand.archive_id,
                incoming_seeded=cand.seeded,
                incoming_channel=cand.channel,
                incoming_tone=cand.tone,
            )
            self._rewrite_disk()
            return ev.event_id

        self._seq += 1
        eid = f"emb:{self._seq}"
        cand.event_id = eid
        self._events.append(cand)
        self._append_disk(cand)
        return eid

    async def search_by_vector_with_stats(
        self,
        q_vec: Sequence[float],
        *,
        k: int = 5,
        now_ms: int | None = None,
        entity_ids: Sequence[str] = (),
        entity_boost: float = 0.08,
    ) -> EpisodicSearchOutcome:
        if self._evict_expired(now_ms):
            self._rewrite_disk()
        pool_size = len(self._events)
        vec_list = [float(v) for v in q_vec]
        if not vec_list or pool_size == 0:
            return EpisodicSearchOutcome([], pool_size, 0.0, 0.0, 0.0)

        ent_set = {str(e).strip().lower() for e in entity_ids if str(e).strip()}
        all_scores: list[float] = []
        hits: list[MemoryHit] = []
        for ev in self._events:
            if len(ev.embedding) != len(vec_list):
                continue
            base = _cosine(vec_list, ev.embedding)
            boost = 0.0
            if ent_set and ev.entities:
                ev_ents = {str(e).strip().lower() for e in ev.entities}
                if ent_set & ev_ents:
                    boost = float(entity_boost)
            score = min(1.0, base + boost)
            all_scores.append(score)
            hits.append(MemoryHit(entry_id=ev.event_id, text=ev.fact, score=score, meta=ev.to_meta(), event=ev))

        top1, median, margin = _compute_margin(all_scores)
        hits.sort(key=lambda h: (-h.score, h.entry_id))
        return EpisodicSearchOutcome(
            hits=hits[: max(1, int(k))],
            pool_size=pool_size,
            top1_score=top1,
            background_median=median,
            margin=margin,
        )

    async def search_with_stats(
        self,
        query: str,
        *,
        k: int = 5,
        now_ms: int | None = None,
        entity_ids: Sequence[str] = (),
        entity_boost: float = 0.08,
    ) -> EpisodicSearchOutcome:
        if self._evict_expired(now_ms):
            self._rewrite_disk()
        pool_size = len(self._events)
        clean = str(query or "").strip()
        if not clean or pool_size == 0:
            return EpisodicSearchOutcome([], pool_size, 0.0, 0.0, 0.0)

        q_vec = await self._embed_one(clean)
        return await self.search_by_vector_with_stats(
            q_vec,
            k=k,
            now_ms=now_ms,
            entity_ids=entity_ids,
            entity_boost=entity_boost,
        )

    async def search(self, text: str, k: int = 5, *, now_ms: int | None = None) -> list[MemoryHit]:
        return (await self.search_with_stats(text, k=k, now_ms=now_ms)).hits

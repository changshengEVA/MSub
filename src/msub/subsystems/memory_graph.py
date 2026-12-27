"""Entity knowledge graph storing strictly entities, aliases, stable attributes, and relations.

Storage iron rule: events NEVER live as nodes in this graph. Every consolidated attribute, alias,
or relation carries lightweight ``evidence_ids`` pointers back to ``EpisodicEvent.event_id``.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any

VALID_ENTITY_TYPES = frozenset({"person", "self", "channel", "concept"})

TRUST_TIER_CAPS: dict[str, float] = {
    "system_verified": 0.95,
    "owner_direct": 0.90,
    "self_committed": 0.80,
    "corroborated": 0.75,
    "contact_direct": 0.65,
    "group_unverified": 0.25,
}

_PROTECTED_ALIASES = frozenset({"主人", "owner", "开发者", "管理员"})
_LOW_CONF_THRESHOLD = 0.45
_LOW_CONF_DECAY_TAU_MS = 6 * 3_600_000.0
_PRUNE_CONF_FLOOR = 0.05
_CORROBORATE_BOOST = 0.12
_RETRIEVAL_REINFORCE_BOOST = 0.04


def _clamp_conf(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _effective_confidence(base_conf: float, updated_ms: int, now_ms: int | None) -> float:
    if now_ms is None or base_conf >= _LOW_CONF_THRESHOLD:
        return base_conf
    dt = max(0.0, float(now_ms) - float(updated_ms))
    if dt <= 0.0:
        return base_conf
    return base_conf * math.exp(-dt / _LOW_CONF_DECAY_TAU_MS)


def _merge_evidence(existing: list[str], incoming: Sequence[str]) -> list[str]:
    merged = list(dict.fromkeys([*(str(x) for x in existing if x), *(str(x) for x in incoming if x)]))
    return merged[-32:]


@dataclass
class AttributeEntry:
    """Single versioned attribute belonging to an entity node (superseded rather than hard-deleted)."""

    attr_id: str
    key: str
    value: str
    confidence: float
    trust_tier: str
    evidence_ids: list[str]
    updated_ms: int
    superseded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attr_id": self.attr_id,
            "key": self.key,
            "value": self.value,
            "confidence": round(float(self.confidence), 4),
            "trust_tier": self.trust_tier,
            "evidence_ids": list(self.evidence_ids),
            "updated_ms": int(self.updated_ms),
            "superseded_by": self.superseded_by,
        }


@dataclass
class RelationEdge:
    """Directed stable relationship edge between two entity nodes."""

    edge_id: str
    source_id: str
    rel: str
    target_id: str
    confidence: float
    trust_tier: str
    evidence_ids: list[str]
    updated_ms: int
    superseded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "rel": self.rel,
            "target_id": self.target_id,
            "confidence": round(float(self.confidence), 4),
            "trust_tier": self.trust_tier,
            "evidence_ids": list(self.evidence_ids),
            "updated_ms": int(self.updated_ms),
            "superseded_by": self.superseded_by,
        }


@dataclass
class EntityNode:
    """Canonical entity node representing a person, self, channel, or concept (never an event)."""

    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: list[str] = field(default_factory=list)
    alias_confidence: dict[str, float] = field(default_factory=dict)
    attributes: list[AttributeEntry] = field(default_factory=list)
    updated_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "canonical_name": self.canonical_name,
            "entity_type": self.entity_type,
            "aliases": list(self.aliases),
            "alias_confidence": {k: round(float(v), 4) for k, v in self.alias_confidence.items()},
            "attributes": [a.to_dict() for a in self.attributes],
            "updated_ms": int(self.updated_ms),
        }


@dataclass(frozen=True)
class EntityOneHopView:
    """High-confidence 1-hop profile of a matched entity node."""

    node: EntityNode
    attributes: tuple[AttributeEntry, ...]
    outgoing: tuple[RelationEdge, ...]
    incoming: tuple[RelationEdge, ...]


@dataclass(frozen=True)
class SpreadResult:
    """Result of 2-hop spreading activation over the entity knowledge graph."""

    entity_ids: list[str]
    weights: dict[str, float]
    edge_summaries: list[str]


class EntityKnowledgeGraph:
    """In-memory microsecond entity graph with trust-tier anti-poisoning and atomic JSON persistence."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path: Path | None = Path(path) if path is not None else None
        self._nodes: dict[str, EntityNode] = {}
        self._edges: list[RelationEdge] = []
        self._attr_seq: int = 0
        self._edge_seq: int = 0
        if self._path is not None:
            self._load()

    def get_node(self, entity_id: str) -> EntityNode | None:
        return self._nodes.get(str(entity_id or "").strip())

    def list_nodes(self) -> list[EntityNode]:
        return list(self._nodes.values())

    def list_edges(self, *, active_only: bool = True) -> list[RelationEdge]:
        if not active_only:
            return list(self._edges)
        return [e for e in self._edges if e.superseded_by is None]

    def _next_attr_id(self) -> str:
        self._attr_seq += 1
        return f"attr:{self._attr_seq}"

    def _next_edge_id(self) -> str:
        self._edge_seq += 1
        return f"edge:{self._edge_seq}"

    def _validate_entity_type(self, entity_type: str) -> str:
        clean = str(entity_type or "").strip().lower()
        if clean not in VALID_ENTITY_TYPES:
            raise ValueError(
                f"Invalid entity_type '{entity_type}': knowledge graph allows only {sorted(VALID_ENTITY_TYPES)} (events are forbidden)"
            )
        return clean

    def _cap_confidence(self, trust_tier: str, requested: float | None) -> tuple[str, float]:
        tier = str(trust_tier or "group_unverified").strip().lower()
        if tier not in TRUST_TIER_CAPS:
            tier = "group_unverified"
        cap = TRUST_TIER_CAPS[tier]
        if requested is None:
            return tier, cap
        return tier, min(cap, _clamp_conf(requested))

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "attr_seq": self._attr_seq,
            "edge_seq": self._edge_seq,
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": [e.to_dict() for e in self._edges],
        }
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self._path)

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return
        if not isinstance(raw, dict):
            return
        self._attr_seq = int(raw.get("attr_seq", 0))
        self._edge_seq = int(raw.get("edge_seq", 0))
        for nd in raw.get("nodes") or ():
            if not isinstance(nd, dict):
                continue
            eid = str(nd.get("entity_id") or "").strip()
            cname = str(nd.get("canonical_name") or "").strip()
            etype = str(nd.get("entity_type") or "").strip().lower()
            if not eid or not cname or etype not in VALID_ENTITY_TYPES:
                continue
            attrs: list[AttributeEntry] = []
            for ad in nd.get("attributes") or ():
                if not isinstance(ad, dict):
                    continue
                attrs.append(
                    AttributeEntry(
                        attr_id=str(ad.get("attr_id") or self._next_attr_id()),
                        key=str(ad.get("key") or "").strip(),
                        value=str(ad.get("value") or "").strip(),
                        confidence=_clamp_conf(ad.get("confidence", 0.25)),
                        trust_tier=str(ad.get("trust_tier") or "group_unverified"),
                        evidence_ids=[str(x) for x in (ad.get("evidence_ids") or ()) if str(x)],
                        updated_ms=int(ad.get("updated_ms", 0)),
                        superseded_by=str(ad["superseded_by"]) if ad.get("superseded_by") else None,
                    )
                )
            self._nodes[eid] = EntityNode(
                entity_id=eid,
                canonical_name=cname,
                entity_type=etype,
                aliases=[str(a) for a in (nd.get("aliases") or ()) if str(a).strip()],
                alias_confidence={
                    str(k): _clamp_conf(v)
                    for k, v in (nd.get("alias_confidence") or {}).items()
                    if str(k).strip()
                },
                attributes=attrs,
                updated_ms=int(nd.get("updated_ms", 0)),
            )
        for ed in raw.get("edges") or ():
            if not isinstance(ed, dict):
                continue
            src = str(ed.get("source_id") or "").strip()
            tgt = str(ed.get("target_id") or "").strip()
            rel = str(ed.get("rel") or "").strip()
            if not src or not tgt or not rel:
                continue
            self._edges.append(
                RelationEdge(
                    edge_id=str(ed.get("edge_id") or self._next_edge_id()),
                    source_id=src,
                    rel=rel,
                    target_id=tgt,
                    confidence=_clamp_conf(ed.get("confidence", 0.25)),
                    trust_tier=str(ed.get("trust_tier") or "group_unverified"),
                    evidence_ids=[str(x) for x in (ed.get("evidence_ids") or ()) if str(x)],
                    updated_ms=int(ed.get("updated_ms", 0)),
                    superseded_by=str(ed["superseded_by"]) if ed.get("superseded_by") else None,
                )
            )

    def upsert_entity(
        self,
        entity_id: str,
        canonical_name: str,
        entity_type: str,
        *,
        aliases: Sequence[str] = (),
        trust_tier: str = "owner_direct",
        confidence: float | None = None,
        now_ms: int = 0,
        persist: bool = True,
    ) -> EntityNode:
        eid = str(entity_id or "").strip()
        cname = str(canonical_name or "").strip()
        etype = self._validate_entity_type(entity_type)
        if not eid or not cname:
            raise ValueError("entity_id and canonical_name must be non-empty")

        tier, eff_conf = self._cap_confidence(trust_tier, confidence)
        node = self._nodes.get(eid)
        if node is None:
            node = EntityNode(
                entity_id=eid,
                canonical_name=cname,
                entity_type=etype,
                aliases=[],
                alias_confidence={},
                attributes=[],
                updated_ms=int(now_ms),
            )
            self._nodes[eid] = node
        else:
            if tier != "group_unverified" and cname and cname != node.canonical_name:
                if node.canonical_name not in node.aliases:
                    node.aliases.append(node.canonical_name)
                    node.alias_confidence[node.canonical_name] = max(
                        node.alias_confidence.get(node.canonical_name, 0.0), 0.70
                    )
                node.canonical_name = cname
            node.updated_ms = max(node.updated_ms, int(now_ms))

        for raw_alias in aliases:
            alias = str(raw_alias or "").strip()
            if not alias or alias == node.canonical_name:
                continue
            if tier == "group_unverified" and alias.lower() in _PROTECTED_ALIASES:
                continue
            if alias not in node.aliases:
                node.aliases.append(alias)
            prev_c = node.alias_confidence.get(alias, 0.0)
            if tier == "group_unverified":
                node.alias_confidence[alias] = max(prev_c, min(eff_conf, TRUST_TIER_CAPS["group_unverified"]))
            else:
                node.alias_confidence[alias] = max(prev_c, eff_conf)

        if persist:
            self._save()
        return node

    def set_attribute(
        self,
        entity_id: str,
        key: str,
        value: str,
        *,
        trust_tier: str = "group_unverified",
        confidence: float | None = None,
        evidence_ids: Sequence[str] = (),
        now_ms: int = 0,
        persist: bool = True,
    ) -> AttributeEntry | None:
        node = self._nodes.get(str(entity_id or "").strip())
        if node is None:
            raise KeyError(f"Unknown entity_id: {entity_id}")
        clean_k = str(key or "").strip()
        clean_v = str(value or "").strip()
        if not clean_k or not clean_v:
            return None
        ev_ids = [str(x).strip() for x in evidence_ids if str(x).strip()]
        if not ev_ids:
            raise ValueError("Attribute writes require non-empty evidence_ids pointing to EpisodicEvent")

        tier, eff_conf = self._cap_confidence(trust_tier, confidence)
        active_same_key = [
            a for a in node.attributes if a.key == clean_k and a.superseded_by is None
        ]

        # Corroborate identical active value.
        for attr in active_same_key:
            if attr.value == clean_v:
                before_n = len(attr.evidence_ids)
                attr.evidence_ids = _merge_evidence(attr.evidence_ids, ev_ids)
                attr.updated_ms = max(attr.updated_ms, int(now_ms))
                if tier != "group_unverified":
                    attr.confidence = max(attr.confidence, eff_conf)
                    if TRUST_TIER_CAPS.get(tier, 0.0) >= TRUST_TIER_CAPS.get(attr.trust_tier, 0.0):
                        attr.trust_tier = tier
                elif len(attr.evidence_ids) > before_n:
                    attr.confidence = min(0.90, attr.confidence + _CORROBORATE_BOOST)
                    if len(attr.evidence_ids) >= 2 and attr.confidence >= 0.45:
                        attr.trust_tier = "corroborated"
                if persist:
                    self._save()
                return attr

        # Anti-poisoning: unverified group chatter must NEVER supersede trusted attributes.
        for attr in active_same_key:
            cur_conf = _effective_confidence(attr.confidence, attr.updated_ms, now_ms)
            if tier == "group_unverified" and cur_conf >= 0.60:
                return None

        new_attr = AttributeEntry(
            attr_id=self._next_attr_id(),
            key=clean_k,
            value=clean_v,
            confidence=eff_conf,
            trust_tier=tier,
            evidence_ids=_merge_evidence([], ev_ids),
            updated_ms=int(now_ms),
            superseded_by=None,
        )
        # Mark conflicting active entries superseded (preserve history rather than deleting).
        for attr in active_same_key:
            if tier != "group_unverified" or eff_conf >= attr.confidence:
                attr.superseded_by = new_attr.attr_id

        node.attributes.append(new_attr)
        node.updated_ms = max(node.updated_ms, int(now_ms))
        if persist:
            self._save()
        return new_attr

    def set_relation(
        self,
        source_id: str,
        rel: str,
        target_id: str,
        *,
        trust_tier: str = "group_unverified",
        confidence: float | None = None,
        evidence_ids: Sequence[str] = (),
        now_ms: int = 0,
        persist: bool = True,
    ) -> RelationEdge | None:
        src = str(source_id or "").strip()
        tgt = str(target_id or "").strip()
        clean_rel = str(rel or "").strip()
        if src not in self._nodes or tgt not in self._nodes or not clean_rel:
            return None
        ev_ids = [str(x).strip() for x in evidence_ids if str(x).strip()]
        if not ev_ids:
            raise ValueError("Relation writes require non-empty evidence_ids pointing to EpisodicEvent")

        tier, eff_conf = self._cap_confidence(trust_tier, confidence)
        for edge in self._edges:
            if edge.superseded_by is not None:
                continue
            if edge.source_id == src and edge.rel == clean_rel and edge.target_id == tgt:
                before_n = len(edge.evidence_ids)
                edge.evidence_ids = _merge_evidence(edge.evidence_ids, ev_ids)
                edge.updated_ms = max(edge.updated_ms, int(now_ms))
                if tier != "group_unverified":
                    edge.confidence = max(edge.confidence, eff_conf)
                    if TRUST_TIER_CAPS.get(tier, 0.0) >= TRUST_TIER_CAPS.get(edge.trust_tier, 0.0):
                        edge.trust_tier = tier
                elif len(edge.evidence_ids) > before_n:
                    edge.confidence = min(0.90, edge.confidence + _CORROBORATE_BOOST)
                    if len(edge.evidence_ids) >= 2 and edge.confidence >= 0.45:
                        edge.trust_tier = "corroborated"
                if persist:
                    self._save()
                return edge

        new_edge = RelationEdge(
            edge_id=self._next_edge_id(),
            source_id=src,
            rel=clean_rel,
            target_id=tgt,
            confidence=eff_conf,
            trust_tier=tier,
            evidence_ids=_merge_evidence([], ev_ids),
            updated_ms=int(now_ms),
            superseded_by=None,
        )
        self._edges.append(new_edge)
        if persist:
            self._save()
        return new_edge

    def prune_decayed(self, now_ms: int) -> int:
        removed = 0
        for node in self._nodes.values():
            before = len(node.attributes)
            node.attributes = [
                a
                for a in node.attributes
                if a.superseded_by is not None
                or a.confidence >= _LOW_CONF_THRESHOLD
                or _effective_confidence(a.confidence, a.updated_ms, now_ms) >= _PRUNE_CONF_FLOOR
            ]
            removed += before - len(node.attributes)
        before_e = len(self._edges)
        self._edges = [
            e
            for e in self._edges
            if e.superseded_by is not None
            or e.confidence >= _LOW_CONF_THRESHOLD
            or _effective_confidence(e.confidence, e.updated_ms, now_ms) >= _PRUNE_CONF_FLOOR
        ]
        removed += before_e - len(self._edges)
        if removed:
            self._save()
        return removed

    def match_entities(
        self,
        text: str,
        *,
        sender_id: str = "",
        sender_name: str = "",
        platform: str = "",
        min_alias_confidence: float = 0.60,
        now_ms: int | None = None,
    ) -> list[tuple[EntityNode, str]]:
        """Fast local match returning ``(node, matched_surface)`` pairs."""
        del now_ms
        matched: dict[str, tuple[EntityNode, str]] = {}
        clean_text = str(text or "").strip().lower()
        clean_sender_id = str(sender_id or "").strip()
        clean_sender_name = str(sender_name or "").strip()
        clean_plat = str(platform or "").strip().lower()

        if clean_sender_id:
            candidates_id = [
                f"{clean_plat}_user:{clean_sender_id}" if clean_plat else "",
                f"user:{clean_sender_id}",
                clean_sender_id,
            ]
            for cid in candidates_id:
                if cid and cid in self._nodes:
                    matched[cid] = (self._nodes[cid], clean_sender_name or self._nodes[cid].canonical_name)
                    break

        surfaces: list[tuple[int, str, EntityNode, str]] = []
        for node in self._nodes.values():
            if len(node.canonical_name) >= 2:
                surfaces.append((len(node.canonical_name), node.canonical_name.lower(), node, node.canonical_name))
            for alias in node.aliases:
                conf = node.alias_confidence.get(alias, 0.0)
                if conf < min_alias_confidence:
                    continue
                if len(alias) >= 2:
                    surfaces.append((len(alias), alias.lower(), node, alias))

        surfaces.sort(key=lambda row: (-row[0], row[1]))
        sender_low = clean_sender_name.lower()
        for _ln, low_surf, node, orig_surf in surfaces:
            if node.entity_id in matched:
                continue
            if sender_low and (low_surf == sender_low or low_surf in sender_low):
                matched[node.entity_id] = (node, orig_surf)
            elif clean_text and low_surf in clean_text:
                matched[node.entity_id] = (node, orig_surf)

        return list(matched.values())

    def query_1hop(
        self,
        entity_id: str,
        *,
        min_confidence: float = 0.60,
        now_ms: int | None = None,
    ) -> EntityOneHopView | None:
        node = self._nodes.get(str(entity_id or "").strip())
        if node is None:
            return None
        attrs = tuple(
            a
            for a in node.attributes
            if a.superseded_by is None
            and _effective_confidence(a.confidence, a.updated_ms, now_ms) >= min_confidence
        )
        outgoing = tuple(
            e
            for e in self._edges
            if e.superseded_by is None
            and e.source_id == node.entity_id
            and _effective_confidence(e.confidence, e.updated_ms, now_ms) >= min_confidence
        )
        incoming = tuple(
            e
            for e in self._edges
            if e.superseded_by is None
            and e.target_id == node.entity_id
            and _effective_confidence(e.confidence, e.updated_ms, now_ms) >= min_confidence
        )
        return EntityOneHopView(node=node, attributes=attrs, outgoing=outgoing, incoming=incoming)

    def format_disambiguation_echo(
        self,
        entity_id: str,
        *,
        matched_surface: str = "",
        min_confidence: float = 0.65,
        now_ms: int | None = None,
    ) -> str:
        view = self.query_1hop(entity_id, min_confidence=min_confidence, now_ms=now_ms)
        if view is None:
            return ""
        node = view.node
        parts: list[str] = []
        surf = str(matched_surface or "").strip()
        if surf and surf != node.canonical_name:
            parts.append(f"「{surf}」即「{node.canonical_name}」")
        else:
            parts.append(f"「{node.canonical_name}」")

        detail_bits: list[str] = []
        for attr in view.attributes[:3]:
            detail_bits.append(f"{attr.key}={attr.value}")
        for edge in view.outgoing[:2]:
            tgt = self._nodes.get(edge.target_id)
            if tgt is not None:
                detail_bits.append(f"{edge.rel} {tgt.canonical_name}")
        if not detail_bits and not (surf and surf != node.canonical_name):
            return ""
        if detail_bits:
            parts.append("（" + "；".join(detail_bits) + "）")
        return "".join(parts)

    def spread_2hop(
        self,
        seed_entity_ids: Sequence[str],
        *,
        min_confidence: float = 0.55,
        now_ms: int | None = None,
        max_entities: int = 12,
    ) -> SpreadResult:
        weights: dict[str, float] = {}
        queue: deque[tuple[str, int, float]] = deque()
        for raw_id in seed_entity_ids:
            eid = str(raw_id or "").strip()
            if eid in self._nodes and eid not in weights:
                weights[eid] = 1.0
                queue.append((eid, 0, 1.0))

        edge_summaries: list[str] = []
        seen_edges: set[str] = set()
        while queue and len(weights) < max_entities:
            cur_id, depth, cur_w = queue.popleft()
            if depth >= 2:
                continue
            for edge in self._edges:
                if edge.superseded_by is not None:
                    continue
                eff_c = _effective_confidence(edge.confidence, edge.updated_ms, now_ms)
                if eff_c < min_confidence:
                    continue
                if edge.source_id == cur_id:
                    nbr_id = edge.target_id
                elif edge.target_id == cur_id:
                    nbr_id = edge.source_id
                else:
                    continue
                if nbr_id not in self._nodes:
                    continue
                next_w = round(cur_w * eff_c * 0.72, 4)
                if edge.edge_id not in seen_edges:
                    seen_edges.add(edge.edge_id)
                    sn = self._nodes[edge.source_id].canonical_name
                    tn = self._nodes[edge.target_id].canonical_name
                    edge_summaries.append(f"{sn} {edge.rel} {tn}")
                if nbr_id not in weights or next_w > weights[nbr_id]:
                    weights[nbr_id] = next_w
                    if depth + 1 < 2 and len(weights) < max_entities:
                        queue.append((nbr_id, depth + 1, next_w))

        ordered = sorted(weights.keys(), key=lambda eid: (-weights[eid], eid))
        return SpreadResult(entity_ids=ordered, weights=weights, edge_summaries=edge_summaries[:8])

    def reinforce_by_event(
        self,
        entity_ids: Sequence[str],
        event_id: str,
        now_ms: int,
    ) -> int:
        changed = 0
        ent_set = {str(e).strip() for e in entity_ids if str(e).strip()}
        ev_id = str(event_id or "").strip()
        for eid, node in self._nodes.items():
            if ent_set and eid not in ent_set:
                continue
            for attr in node.attributes:
                if attr.superseded_by is None and ev_id and ev_id in attr.evidence_ids:
                    attr.confidence = min(0.98, attr.confidence + _RETRIEVAL_REINFORCE_BOOST)
                    attr.updated_ms = max(attr.updated_ms, int(now_ms))
                    changed += 1
        for edge in self._edges:
            if edge.superseded_by is None and ev_id and ev_id in edge.evidence_ids:
                edge.confidence = min(0.98, edge.confidence + _RETRIEVAL_REINFORCE_BOOST)
                edge.updated_ms = max(edge.updated_ms, int(now_ms))
                changed += 1
        if changed:
            self._save()
        return changed

    def export_stable_knowledge(
        self,
        *,
        min_confidence: float = 0.75,
        now_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for node in self._nodes.values():
            attrs = [
                a.to_dict()
                for a in node.attributes
                if a.superseded_by is None
                and _effective_confidence(a.confidence, a.updated_ms, now_ms) >= min_confidence
            ]
            if not attrs and not node.aliases:
                continue
            out.append(
                {
                    "entity_id": node.entity_id,
                    "canonical_name": node.canonical_name,
                    "entity_type": node.entity_type,
                    "aliases": [
                        a for a in node.aliases if node.alias_confidence.get(a, 0.0) >= min_confidence
                    ],
                    "attributes": attrs,
                }
            )
        for edge in self._edges:
            if edge.superseded_by is None and _effective_confidence(edge.confidence, edge.updated_ms, now_ms) >= min_confidence:
                out.append({"edge": edge.to_dict()})
        return out

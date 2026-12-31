"""Asynchronous memory subsystem v2: episodic store, entity graph, event consolidation & three-mode recall."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from msub.contracts.clock import CancelHandle, RuntimeContext
from msub.contracts.media import DEFAULT_PERCEPT_REGISTRY, PerceptRegistry
from msub.contracts.signals import BroadcastPacket, SignalKind
from msub.subsystems.archive import ArchiveStore
from msub.subsystems.base import BaseSubsystem
from msub.subsystems.memory_consolidator import (
    ConsolidationResult,
    DraftEpisodicEvent,
    EntityUpdate,
    EpisodeConsolidator,
    LLMConsolidator,
    RawEpisodeItem,
    RuleConsolidator,
)
from msub.subsystems.memory_episodic import (
    DEFAULT_STABILITY_MS,
    MAX_STABILITY_MS,
    RETENTION_FLOOR,
    SEEDED_STABILITY_MS,
    EmbeddingMemoryStore,
    EpisodicEvent,
    EpisodicSearchOutcome,
    KeywordMemoryStore,
    MemoryHit,
    MemoryStore,
    _EMBEDDING_MERGE_THRESHOLD,
    _KEYWORD_MERGE_THRESHOLD,
    _bigram_jaccard,
    _char_bigrams,
    _cosine,
    _normalize_text,
)
from msub.subsystems.memory_graph import EntityKnowledgeGraph
from msub.subsystems.reasoning.working_memory import is_low_info_placeholder
from msub.subsystems.resolution import keyword_relevance

_LEADING_TAG_RE = re.compile(r"^[（(][^）)]{1,28}[）)]\s*")

_RAW_BUFFER_KINDS = frozenset({
    SignalKind.SENSORY_ONSET,
    SignalKind.THOUGHT,
    SignalKind.VOLITION,
    SignalKind.EFFERENCE_COPY,
    SignalKind.EPISODIC_INTENTION,
})
_RETRIEVE_KINDS = frozenset({
    SignalKind.SENSORY_ONSET,
    SignalKind.THOUGHT,
    SignalKind.EPISODIC_INTENTION,
    SignalKind.LONG_TERM_DRIVE,
})
_PERCEPTUAL_SAMPLING_TOOLS = frozenset({"gaze"})

_COMPLEMENT_OVERLAP_THRESHOLD = 0.72
_REINFORCE_RELEVANCE_THRESHOLD = 0.22
_MARGIN_POOL_MIN = 4
_DEFAULT_ENTITY_COOLDOWN_MS = 10 * 60_000
_DEFAULT_REINFORCE_WINDOW_MS = 60_000
_DEFAULT_SETTLE_MS = 30_000
_DEFAULT_MAX_EVENTS = 24
_DEFAULT_MAX_MS = 120_000


@dataclass(frozen=True)
class _PendingReinforcement:
    entry_id: str
    fact: str
    entity_ids: tuple[str, ...]
    echo_signal_id: str
    emitted_ms: int


def _format_past_age(dt_ms: int) -> str:
    if dt_ms < 60_000:
        return "刚刚"
    if dt_ms < 3_600_000:
        return f"约{max(1, dt_ms // 60_000)}分钟前"
    if dt_ms < 86_400_000:
        return f"约{max(1, dt_ms // 3_600_000)}小时前"
    return f"约{max(1, dt_ms // 86_400_000)}天前"


def _format_channel_label(channel: str) -> str:
    ch = str(channel or "").strip().lower()
    if not ch:
        return ""
    if ch.startswith("im_qq_g"):
        return "QQ群"
    if ch.startswith("im_qq"):
        return "QQ私聊"
    if ch == "chat_desktop" or ch.startswith("chat_"):
        return "桌面私聊"
    if ch.startswith("avatar_"):
        return "虚拟形象"
    if ch == "dialog":
        return "对话"
    if ch == "tool":
        return "工具"
    if ch == "work":
        return "工作区"
    if ch == "env":
        return "环境"
    return ch


def _format_memory_echo(fact: str, event: EpisodicEvent | None, emit_now: int) -> str:
    parts: list[str] = []
    if event is not None and event.created_ms >= 0 and emit_now > event.created_ms:
        parts.append(_format_past_age(emit_now - event.created_ms))
    if event is not None and event.channel:
        ch_lbl = _format_channel_label(event.channel)
        if ch_lbl:
            parts.append(ch_lbl)
    if parts:
        return f"（记忆回声 · {' · '.join(parts)}）{fact}"
    return f"（记忆回声）{fact}"


class MemorySubsystem(BaseSubsystem):
    """Long-term associative memory: episodic store + entity graph + event consolidation + three-mode recall."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        graph: EntityKnowledgeGraph | None = None,
        consolidator: EpisodeConsolidator | None = None,
        archive: ArchiveStore | None = None,
        refractory_ms: int = 30 * 60_000,
        recent_exclusion_ms: int = 10 * 60_000,
        min_latency_ms: int = 800,
        episode_gap_ms: int | None = None,
        episode_settle_ms: int = _DEFAULT_SETTLE_MS,
        episode_max_ms: int = _DEFAULT_MAX_MS,
        episode_max_events: int = _DEFAULT_MAX_EVENTS,
        min_encode_urgency: float = 0.75,
        threshold: float | None = None,
        min_margin: float | None = None,
        entity_mention_cooldown_ms: int = _DEFAULT_ENTITY_COOLDOWN_MS,
        reinforcement_window_ms: int = _DEFAULT_REINFORCE_WINDOW_MS,
        percept_registry: PerceptRegistry = DEFAULT_PERCEPT_REGISTRY,
        name: str = "memory",
    ) -> None:
        super().__init__(name)
        self.store = store
        self._percept_registry = percept_registry
        self.graph: EntityKnowledgeGraph = graph if graph is not None else EntityKnowledgeGraph()
        self.consolidator: EpisodeConsolidator = (
            consolidator if consolidator is not None else RuleConsolidator()
        )
        self.archive = archive
        self.refractory_ms = int(refractory_ms)
        self.recent_exclusion_ms = int(recent_exclusion_ms)
        self.min_latency_ms = int(min_latency_ms)
        eff_settle = episode_settle_ms if episode_gap_ms is None else episode_gap_ms
        self.episode_gap_ms = max(0, int(eff_settle))
        self.episode_settle_ms = self.episode_gap_ms
        self.episode_max_ms = max(1, int(episode_max_ms))
        self.episode_max_events = max(1, int(episode_max_events))
        self.min_encode_urgency = float(min_encode_urgency)
        self.threshold = float(store.default_threshold if threshold is None else threshold)
        default_margin = float(getattr(store, "default_min_margin", 0.06))
        self.min_margin = default_margin if min_margin is None else max(0.0, float(min_margin))
        self.entity_mention_cooldown_ms = max(0, int(entity_mention_cooldown_ms))
        self.reinforcement_window_ms = max(0, int(reinforcement_window_ms))

        known_fn = getattr(store, "known_texts", None)
        self._encoded_texts: set[str] = set(known_fn()) if callable(known_fn) else set()
        self._recent_facts: list[str] = []
        self._last_recalled_ms: dict[str, int] = {}
        self._last_entity_echo_ms: dict[str, int] = {}
        self._pending_reinforcements: list[_PendingReinforcement] = []
        self._episode_items: list[RawEpisodeItem] = []
        self._episode_start_ms: int | None = None
        self._episode_active_origin: str = ""
        self._flush_handle: CancelHandle | None = None

    def add_memory(
        self,
        text: str,
        meta: dict[str, Any] | None = None,
        *,
        channel: str = "",
        entities: Sequence[str] = (),
        tone: str = "",
    ) -> None:
        clean = str(text).strip()
        if not clean:
            return
        now = self.ctx.now_ms()
        entry_meta: dict[str, Any] = {
            "created_ms": now,
            "seeded": True,
            **(meta or {}),
        }
        if channel:
            entry_meta["channel"] = channel
        if entities:
            entry_meta["entities"] = list(entities)
        if tone:
            entry_meta["tone"] = tone
        self._encoded_texts.add(clean)

        async def _store() -> None:
            await self.store.add(clean, entry_meta)

        self.ctx.spawn(_store())

    async def _search_with_stats(
        self,
        query: str,
        *,
        k: int = 5,
        now_ms: int | None = None,
        entity_ids: Sequence[str] = (),
    ) -> EpisodicSearchOutcome:
        fn = getattr(self.store, "search_with_stats", None)
        if callable(fn):
            return await fn(query, k=k, now_ms=now_ms, entity_ids=entity_ids)
        try:
            hits = await self.store.search(query, k=k, now_ms=now_ms)  # type: ignore[call-arg]
        except TypeError:
            hits = await self.store.search(query, k=k)
        top1 = hits[0].score if hits else 0.0
        return EpisodicSearchOutcome(hits=hits, pool_size=len(hits), top1_score=top1, background_median=0.0, margin=top1)

    def _explain_ineligible(self, hit: MemoryHit, focus_id: str, now_ms: int) -> str | None:
        if hit.score < self.threshold:
            return "below_threshold"
        if hit.meta.get("source_signal_id") == focus_id:
            return "same_source_signal"
        src_ids = hit.meta.get("source_signal_ids")
        if isinstance(src_ids, (list, tuple, set)) and focus_id in src_ids:
            return "same_source_signal"
        if not hit.meta.get("seeded", False) and not hit.meta.get("_preloaded", False):
            created_ms = hit.meta.get("created_ms")
            if isinstance(created_ms, (int, float)) and 0 <= (now_ms - created_ms) < self.recent_exclusion_ms:
                return "recent_exclusion"
        last_rec = self._last_recalled_ms.get(hit.entry_id)
        if last_rec is not None and 0 <= (now_ms - last_rec) < self.refractory_ms:
            return "refractory_cooldown"
        norm_txt = _normalize_text(hit.text)
        if norm_txt:
            last_txt = self._last_recalled_ms.get(f"text:{norm_txt}")
            if last_txt is not None and 0 <= (now_ms - last_txt) < self.refractory_ms:
                return "refractory_cooldown"
        return None

    def _is_eligible(self, hit: MemoryHit, focus_id: str, now_ms: int) -> bool:
        return self._explain_ineligible(hit, focus_id, now_ms) is None

    def _cancel_flush_timer(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None

    def _on_episode_timer(self) -> None:
        self._flush_handle = None
        self._flush_episode()

    def _apply_entity_updates(
        self,
        updates: Sequence[EntityUpdate],
        evidence_ids: Sequence[str],
        now_ms: int,
    ) -> None:
        if not updates or not evidence_ids:
            return
        for up in updates:
            try:
                self.graph.upsert_entity(
                    up.entity_id,
                    up.canonical_name,
                    up.entity_type,
                    aliases=up.aliases,
                    trust_tier=up.trust_tier,
                    confidence=up.confidence,
                    now_ms=now_ms,
                )
                if up.attr_key and up.attr_value:
                    self.graph.set_attribute(
                        up.entity_id,
                        up.attr_key,
                        up.attr_value,
                        trust_tier=up.trust_tier,
                        confidence=up.confidence,
                        evidence_ids=evidence_ids,
                        now_ms=now_ms,
                    )
                if up.rel and up.target_id and self.graph.get_node(up.target_id) is not None:
                    self.graph.set_relation(
                        up.entity_id,
                        up.rel,
                        up.target_id,
                        trust_tier=up.trust_tier,
                        confidence=up.confidence,
                        evidence_ids=evidence_ids,
                        now_ms=now_ms,
                    )
            except (ValueError, KeyError):
                continue

    def _flush_episode(self) -> None:
        self._cancel_flush_timer()
        if not self._episode_items:
            self._episode_start_ms = None
            self._episode_active_origin = ""
            return
        items = self._episode_items
        self._episode_items = []
        self._episode_start_ms = None
        self._episode_active_origin = ""

        recent_snapshot = list(self._recent_facts[-3:])

        async def _consolidate() -> None:
            result = await self.consolidator.consolidate(items, recent_facts=recent_snapshot)
            if not result.events:
                return

            end_ms = items[-1].timestamp_ms
            merge_thr = float(getattr(self.store, "_merge_threshold", _KEYWORD_MERGE_THRESHOLD))
            primary_summary = result.events[0].fact
            archive_lines = [ev.fact for ev in result.events]
            arc_meta: dict[str, Any] = {
                "channel": result.events[0].channel,
                "entities": list(dict.fromkeys(e for ev in result.events for e in ev.entities)),
                "source_signal_ids": list(
                    dict.fromkeys(sid for ev in result.events for sid in ev.source_signal_ids)
                ),
            }

            is_near_dup = False
            if len(result.events) == 1:
                existing = await self._search_with_stats(primary_summary, k=1, now_ms=end_ms)
                if existing.hits and existing.hits[0].score >= merge_thr:
                    is_near_dup = True

            arc_id: str | None = None
            if self.archive is not None and not is_near_dup and primary_summary not in self._encoded_texts:
                arc_id = await self.archive.record_episode(
                    primary_summary,
                    archive_lines,
                    created_ms=end_ms,
                    meta=arc_meta,
                )

            saved_event_ids: list[str] = []
            for draft in result.events:
                self._encoded_texts.add(draft.fact)
                self._recent_facts.append(draft.fact)
                if len(self._recent_facts) > 12:
                    self._recent_facts = self._recent_facts[-12:]
                ev_meta: dict[str, Any] = {
                    "created_ms": int(draft.created_ms or end_ms),
                    "channel": draft.channel,
                    "entities": list(draft.entities),
                    "tone": draft.tone,
                    "source_signal_ids": list(draft.source_signal_ids),
                    "source_signal_id": draft.source_signal_ids[-1] if draft.source_signal_ids else "",
                }
                if arc_id:
                    ev_meta["archive_id"] = arc_id
                eid = await self.store.add(draft.fact, ev_meta)
                if eid:
                    saved_event_ids.append(eid)

            if result.entity_updates and saved_event_ids:
                self._apply_entity_updates(result.entity_updates, saved_event_ids, end_ms)

            self._record_trace(
                "DIAG_MEMORY_CONSOLIDATED",
                self.ctx.now_ms(),
                {
                    "event_count": len(result.events),
                    "facts": [ev.fact for ev in result.events],
                    "archive_id": arc_id,
                    "is_near_dup": is_near_dup,
                    "saved_ids": saved_event_ids,
                    "entity_updates": len(result.entity_updates),
                },
            )

        self.ctx.spawn(_consolidate())

    def _drop_episode_signal(self, signal_id: str) -> None:
        if not signal_id or not self._episode_items:
            return
        before = len(self._episode_items)
        self._episode_items = [it for it in self._episode_items if it.signal_id != signal_id]
        if len(self._episode_items) < before and not self._episode_items:
            self._cancel_flush_timer()
            self._episode_start_ms = None
            self._episode_active_origin = ""

    def _record_raw_item(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        focus = packet.focus
        payload = focus.payload if isinstance(focus.payload, Mapping) else {}
        text = str(payload.get("text") or "").strip()
        tool_name = str(payload.get("tool") or "").strip().lower()
        stim_kind = str(payload.get("stimulus_kind") or "").strip().lower()
        origin = str(payload.get("origin") or "").strip().lower()
        if focus.kind != SignalKind.SENSORY_ONSET and not origin:
            origin = str(payload.get("channel") or "").strip().lower()

        if focus.kind not in _RAW_BUFFER_KINDS:
            return
        if not text and not tool_name:
            return
        # Skip perceptual sampling tools (e.g. gaze) and their returns from episodic memory.
        if tool_name in _PERCEPTUAL_SAMPLING_TOOLS:
            return
        if focus.kind == SignalKind.SENSORY_ONSET and stim_kind == "tool":
            ret_tool = str(payload.get("tool") or "").strip().lower()
            if (
                ret_tool in _PERCEPTUAL_SAMPLING_TOOLS
                or any(
                    text.startswith(f"（工具返回 · {t}）") or text.startswith(f"(工具返回 · {t})")
                    for t in _PERCEPTUAL_SAMPLING_TOOLS
                )
            ):
                return
        # Transport/delivery error rollback: never etch transient send errors or failed speech into long-term memory.
        if focus.kind == SignalKind.EFFERENCE_COPY and bool(payload.get("failed")):
            self._drop_episode_signal(str(payload.get("focus_id") or "").strip())
            return
        if (
            focus.kind == SignalKind.SENSORY_ONSET
            and stim_kind == "system"
            and bool(payload.get("delivery_error"))
        ):
            self._drop_episode_signal(
                str(payload.get("failed_focus_id") or payload.get("focus_id") or "").strip()
            )
            return
        # Skip pure sticker/media placeholders (including quoted replies like [引用「...」] [动画表情]).
        if focus.kind == SignalKind.SENSORY_ONSET and stim_kind not in ("tool", "system", "work"):
            has_media = bool(payload.get("has_media"))
            raw_body = str(payload.get("raw_text") or "").strip()
            if (
                (raw_body and is_low_info_placeholder(raw_body, has_media=has_media))
                or is_low_info_placeholder(text, has_media=has_media)
            ):
                return
        # Skip low-urgency subsymbolic env / vision / audio fluctuations and un-mentioned public group chatter.
        modality = str(payload.get("modality") or "").strip().lower()
        sender_role = str(payload.get("sender_role") or "").strip().lower()
        channel_scope = str(payload.get("channel_scope") or "").strip().lower()
        is_group_env = stim_kind == "env" and (channel_scope == "group" or "_g" in origin)
        if (
            focus.kind == SignalKind.SENSORY_ONSET
            and (stim_kind == "env" or (modality in ("vision", "audio") and stim_kind != "dialog"))
            and float(packet.focus_urgency_u) < self.min_encode_urgency
            and (is_group_env or sender_role != "owner")
        ):
            return
        # Skip preliminary unclosed speech volitions in the readiness brake window.
        if (
            focus.kind == SignalKind.VOLITION
            and not tool_name
            and focus.is_unclosed
            and focus.fired_count < 2
        ):
            return
        # Only capture interrupted efference copies or closed intentions (failed copies handled above).
        if focus.kind == SignalKind.EFFERENCE_COPY and not bool(payload.get("interrupted")):
            return
        if focus.kind == SignalKind.EPISODIC_INTENTION and (
            focus.is_unclosed or bool(payload.get("is_progress_echo"))
        ):
            return

        # Natural boundary: only substantive DIALOG origin channel switches split an ongoing episode.
        # Non-dialog env / vision / audio / tool / system / work events NEVER truncate active dialogs.
        is_external_switch = (
            focus.kind == SignalKind.SENSORY_ONSET
            and stim_kind == "dialog"
            and bool(origin)
        )
        if (
            is_external_switch
            and self._episode_items
            and self._episode_active_origin
            and origin != self._episode_active_origin
        ):
            self._flush_episode()

        raw_item = RawEpisodeItem(
            timestamp_ms=packet.timestamp_ms,
            signal_id=focus.signal_id,
            kind=focus.kind,
            text=text,
            urgency_u=float(packet.focus_urgency_u),
            is_unclosed=bool(focus.is_unclosed),
            stimulus_kind=stim_kind,
            origin=origin,
            channel_scope=str(payload.get("channel_scope") or "").strip().lower(),
            platform=str(payload.get("platform") or "").strip().lower(),
            sender_id=str(payload.get("sender_id") or payload.get("user_id") or "").strip(),
            sender_name=str(payload.get("sender_name") or "").strip(),
            sender_role=str(payload.get("sender_role") or "").strip().lower(),
            tool=tool_name,
            failed=bool(payload.get("failed")),
            interrupted=bool(payload.get("interrupted")),
        )

        # Deduplicate repeated firings of the same signal_id without resetting settle timer.
        for idx, prev in enumerate(self._episode_items):
            if prev.signal_id == focus.signal_id:
                self._episode_items[idx] = raw_item
                return

        if self._episode_start_ms is None:
            self._episode_start_ms = packet.timestamp_ms
        if is_external_switch:
            self._episode_active_origin = origin
        self._episode_items.append(raw_item)

        # Natural boundary: intention closed or capacity ceiling reached.
        if (
            focus.kind == SignalKind.EPISODIC_INTENTION
            or len(self._episode_items) >= self.episode_max_events
        ):
            self._flush_episode()
            return

        if self.episode_gap_ms <= 0:
            self._flush_episode()
        else:
            self._cancel_flush_timer()
            target_ms = min(
                self._episode_start_ms + self.episode_max_ms,
                packet.timestamp_ms + self.episode_gap_ms,
            )
            if target_ms <= packet.timestamp_ms:
                self._flush_episode()
            else:
                self._flush_handle = ctx.schedule_at(target_ms, self._on_episode_timer)

    def _check_prudent_reinforcement(self, packet: BroadcastPacket, now_ms: int) -> None:
        if not self._pending_reinforcements:
            return
        cutoff = now_ms - self.reinforcement_window_ms
        self._pending_reinforcements = [
            pr for pr in self._pending_reinforcements if pr.emitted_ms >= cutoff
        ]
        if not self._pending_reinforcements:
            return

        focus = packet.focus
        payload = focus.payload if isinstance(focus.payload, Mapping) else {}
        if focus.kind not in (SignalKind.THOUGHT, SignalKind.VOLITION):
            return
        if focus.kind == SignalKind.VOLITION and focus.is_unclosed and focus.fired_count < 2:
            return
        focus_text = str(payload.get("text") or "").strip()
        reply_to = str(payload.get("reply_to") or "").strip()
        if not focus_text:
            return

        remaining: list[_PendingReinforcement] = []
        touch_fn = getattr(self.store, "touch", None)
        for pr in self._pending_reinforcements:
            adopted = (
                (reply_to and reply_to == pr.echo_signal_id)
                or keyword_relevance(pr.fact, focus_text) >= _REINFORCE_RELEVANCE_THRESHOLD
            )
            if adopted:
                if callable(touch_fn):
                    touch_fn(pr.entry_id, now_ms)
                self.graph.reinforce_by_event(pr.entity_ids, pr.entry_id, now_ms)
            else:
                remaining.append(pr)
        self._pending_reinforcements = remaining

    def _maybe_emit_entity_cognition(
        self,
        packet: BroadcastPacket,
        now_ms: int,
        *,
        matches: list[tuple[Any, str]] | None = None,
    ) -> list[str]:
        """Mode 1 (Route B): microsecond read-only entity disambiguation on first appearance."""
        focus = packet.focus
        payload = focus.payload if isinstance(focus.payload, Mapping) else {}
        text = str(payload.get("text") or "").strip()
        if focus.kind not in (SignalKind.SENSORY_ONSET, SignalKind.THOUGHT):
            return []

        if matches is None:
            matches = self.graph.match_entities(
                text,
                sender_id=str(payload.get("sender_id") or payload.get("user_id") or ""),
                sender_name=str(payload.get("sender_name") or ""),
                platform=str(payload.get("platform") or ""),
                min_alias_confidence=0.60,
                now_ms=now_ms,
            )
        if not matches:
            return []

        matched_ids = [node.entity_id for node, _ in matches]
        on_stage_entity_ids = {
            str(item.payload.get("entity_id") or "")
            for item in packet.stage
            if item.kind == SignalKind.MEMORY_ECHO
            and item.payload.get("echo_mode") == "entity_cognition"
        }

        for node, surface in matches:
            if node.entity_id in on_stage_entity_ids:
                continue
            last_ms = self._last_entity_echo_ms.get(node.entity_id)
            if last_ms is not None and 0 <= (now_ms - last_ms) < self.entity_mention_cooldown_ms:
                continue
            desc = self.graph.format_disambiguation_echo(
                node.entity_id,
                matched_surface=surface,
                min_confidence=0.65,
                now_ms=now_ms,
            )
            if not desc:
                continue
            self._last_entity_echo_ms[node.entity_id] = now_ms
            self.emit(
                SignalKind.MEMORY_ECHO,
                {
                    "text": f"（实体认知）{desc}",
                    "raw_text": desc,
                    "echo_mode": "entity_cognition",
                    "entity_id": node.entity_id,
                    "reply_to": focus.signal_id,
                },
                p0=0.70,
                u0=0.0,
                tau_p_ms=20_000.0,
                tau_r_ms=1_000.0,
                kappa=0.0,
                anchor_id=focus.signal_id,
            )
            break

        return matched_ids

    def on_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        focus = packet.focus
        now = ctx.now_ms()
        payload = focus.payload if isinstance(focus.payload, Mapping) else {}
        text = str(payload.get("text", "")).strip()
        tool_name = str(payload.get("tool") or "").strip().lower()

        # 0. Validate whether reasoning adopted a recently emitted MEMORY_ECHO.
        self._check_prudent_reinforcement(packet, now)

        # 1. Feed raw episode buffer (MEMORY_ECHO & POLICY_SIGNAL are excluded; tool commands ARE included).
        self._record_raw_item(packet, ctx)

        emb_ref = str(payload.get("embedding_ref") or "").strip()
        focus_vec = self._percept_registry.get_vector(emb_ref) if emb_ref else None
        if not text and focus_vec is None:
            return

        # Engineering compromise for Phase 3: outbound <volition tool="..."> instructions enter the
        # raw episode buffer for objective consolidation, but do not themselves trigger retrieval yet.
        if tool_name:
            return

        # Skip preliminary unclosed speech volitions in readiness window.
        if (
            focus.kind == SignalKind.VOLITION
            and focus.is_unclosed
            and focus.fired_count < 2
        ):
            return

        # 2. Match entities read-only across all retrieval focuses so Mode 3 (LONG_TERM_DRIVE)
        #    also gets seed_entity_ids for 2-hop graph spreading.
        matched_entities = self.graph.match_entities(
            text,
            sender_id=str(payload.get("sender_id") or payload.get("user_id") or ""),
            sender_name=str(payload.get("sender_name") or ""),
            platform=str(payload.get("platform") or ""),
            min_alias_confidence=0.60,
            now_ms=now,
        ) if text else []
        seed_entity_ids = [node.entity_id for node, _ in matched_entities]
        self._maybe_emit_entity_cognition(packet, now, matches=matched_entities)

        if focus.kind not in _RETRIEVE_KINDS:
            return
        # Skip costly retrieval for perceptual sampling tool returns (e.g. gaze)
        # and weak un-attributed ambient env fluctuations.
        stim_kind_ret = str(payload.get("stimulus_kind") or "").strip().lower()
        if focus.kind == SignalKind.SENSORY_ONSET:
            if stim_kind_ret == "system" and bool(payload.get("delivery_error")):
                return
            if (
                focus_vec is None
                and stim_kind_ret not in ("tool", "system", "work")
                and is_low_info_placeholder(
                    str(payload.get("raw_text") or text),
                    has_media=bool(payload.get("has_media")),
                )
            ):
                return
        if focus.kind == SignalKind.SENSORY_ONSET and stim_kind_ret == "tool":
            ret_tool_name = str(payload.get("tool") or "").strip().lower()
            if (
                ret_tool_name in _PERCEPTUAL_SAMPLING_TOOLS
                or any(
                    text.startswith(f"（工具返回 · {t}）") or text.startswith(f"(工具返回 · {t})")
                    for t in _PERCEPTUAL_SAMPLING_TOOLS
                )
            ):
                return
        if (
            focus.kind == SignalKind.SENSORY_ONSET
            and stim_kind_ret == "env"
            and not str(payload.get("sender_role") or "").strip()
            and float(packet.focus_urgency_u) < 0.60
        ):
            return

        # 3. Mode 2 (pattern completion with Margin gate) & Mode 3 (open thought / nocturnal Drive 2-hop deep recall).
        start_ms = now
        focus_id = focus.signal_id
        focus_query = str(payload.get("raw_text", text)).strip()
        is_deep_recall = (
            (focus.kind == SignalKind.THOUGHT and bool(focus.is_unclosed))
            or focus.kind == SignalKind.LONG_TERM_DRIVE
        )

        stage_snippets: list[str] = []
        stage_union_texts: list[str] = [focus_query]
        for item in packet.stage:
            if item.signal_id == focus_id or item.source == self._name:
                continue
            if item.kind == SignalKind.EFFERENCE_COPY:
                continue
            st_txt = str(item.payload.get("raw_text") or item.payload.get("text") or "").strip()
            st_txt = _LEADING_TAG_RE.sub("", st_txt).strip()
            if st_txt:
                stage_union_texts.append(st_txt)
                if st_txt != focus_query and len(stage_snippets) < 2:
                    stage_snippets.append(st_txt)
        context_query = f"{focus_query} {' '.join(stage_snippets)}".strip() if stage_snippets else ""
        stage_union_str = " ".join(stage_union_texts)

        # Graph-guided entity expansion: 1-hop for Mode 2, 2-hop for Mode 3.
        spread_edge_note = ""
        guide_entity_ids = list(seed_entity_ids)
        if is_deep_recall and seed_entity_ids:
            spread = self.graph.spread_2hop(seed_entity_ids, min_confidence=0.55, now_ms=start_ms)
            guide_entity_ids = spread.entity_ids
            if spread.edge_summaries:
                spread_edge_note = "；".join(spread.edge_summaries[:2])

        async def _retrieve() -> None:
            if focus_vec is not None and hasattr(self.store, "search_by_vector_with_stats"):
                primary_out = await self.store.search_by_vector_with_stats(  # type: ignore[attr-defined]
                    focus_vec, k=5, now_ms=start_ms, entity_ids=guide_entity_ids
                )
            else:
                primary_out = await self._search_with_stats(
                    focus_query, k=5, now_ms=start_ms, entity_ids=guide_entity_ids
                )
            merged: dict[str, MemoryHit] = {h.entry_id: h for h in primary_out.hits}
            eff_pool = primary_out.pool_size
            eff_margin = primary_out.margin

            if context_query:
                ctx_out = await self._search_with_stats(
                    context_query, k=5, now_ms=start_ms, entity_ids=guide_entity_ids
                )
                eff_pool = max(eff_pool, ctx_out.pool_size)
                eff_margin = max(eff_margin, ctx_out.margin)
                for h in ctx_out.hits:
                    adj_score = 0.88 * h.score
                    prev = merged.get(h.entry_id)
                    if prev is None or adj_score > prev.score:
                        merged[h.entry_id] = MemoryHit(
                            entry_id=h.entry_id,
                            text=h.text,
                            score=adj_score,
                            meta=h.meta,
                            event=h.event,
                        )

            # Mode 2 peak-sharpness Margin gate (replaces business-string blacklists).
            chosen: MemoryHit | None = None
            margin_ok = is_deep_recall or eff_pool < _MARGIN_POOL_MIN or eff_margin >= self.min_margin
            all_ranked = sorted(merged.values(), key=lambda h: (-h.score, h.entry_id))
            now_chk = ctx.now_ms()
            top_candidates = [
                {
                    "entry_id": h.entry_id,
                    "score": round(float(h.score), 4),
                    "text": h.text[:140],
                    "reject_reason": self._explain_ineligible(h, focus_id, now_chk),
                }
                for h in all_ranked[:5]
            ]
            if margin_ok:
                for hit in all_ranked:
                    if self._is_eligible(hit, focus_id, now_chk):
                        chosen = hit
                        break

            def _emit_mem_diag(
                diag_now: int,
                outcome: str,
                *,
                chosen_id: str | None = None,
                emitted_signal_id: str | None = None,
                u0_val: float | None = None,
            ) -> None:
                payload_diag: dict[str, Any] = {
                    "broadcast_id": int(packet.broadcast_id),
                    "focus_id": focus_id,
                    "query": focus_query,
                    "context_query": context_query,
                    "mode": "deep_recall" if is_deep_recall else "pattern_completion",
                    "pool_size": int(eff_pool),
                    "margin": round(float(eff_margin), 4),
                    "min_margin": round(float(self.min_margin), 4),
                    "threshold": round(float(self.threshold), 4),
                    "margin_passed": bool(margin_ok),
                    "outcome": outcome,
                    "chosen_id": chosen_id,
                    "top_candidates": top_candidates,
                }
                if emitted_signal_id is not None:
                    payload_diag["emitted_signal_id"] = emitted_signal_id
                if u0_val is not None:
                    payload_diag["u0"] = round(float(u0_val), 4)
                self._record_trace("DIAG_MEMORY_RETRIEVAL", diag_now, payload_diag)

            # Mode 3 archival deep recall fallback with 2-hop graph context.
            chosen_archive: tuple[str, str, str, int] | None = None  # (rec_key, archive_id, body, created_ms)
            if chosen is None and is_deep_recall and self.archive is not None:
                arc_query = f"{focus_query} {spread_edge_note}".strip() if spread_edge_note else focus_query
                arc_hits = await self.archive.search_archive(arc_query, k=3)
                arc_now = ctx.now_ms()
                for ah in arc_hits:
                    rec_key = f"archive:{ah.archive_id}"
                    last_rec = self._last_recalled_ms.get(rec_key)
                    if last_rec is not None and 0 <= (arc_now - last_rec) < self.refractory_ms:
                        continue
                    body = (ah.detail if ah.detail and ah.detail != ah.summary else ah.summary).strip()
                    if not body:
                        continue
                    norm_body = _normalize_text(body)
                    if norm_body:
                        last_txt = self._last_recalled_ms.get(f"text:{norm_body}")
                        if last_txt is not None and 0 <= (arc_now - last_txt) < self.refractory_ms:
                            continue
                    chosen_archive = (rec_key, ah.archive_id, body, int(ah.created_ms))
                    break

            if chosen is None and chosen_archive is None:
                _emit_mem_diag(
                    ctx.now_ms(),
                    "rejected_margin" if not margin_ok else "no_eligible_hits",
                )
                return

            elapsed = ctx.now_ms() - start_ms
            if elapsed < self.min_latency_ms:
                await ctx.sleep(self.min_latency_ms - elapsed)

            emit_now = ctx.now_ms()
            if chosen is not None:
                if not self._is_eligible(chosen, focus_id, emit_now):
                    _emit_mem_diag(emit_now, "recheck_ineligible", chosen_id=chosen.entry_id)
                    return
                self._last_recalled_ms[chosen.entry_id] = emit_now
                norm_chosen = _normalize_text(chosen.text)
                if norm_chosen:
                    self._last_recalled_ms[f"text:{norm_chosen}"] = emit_now

                # Mode 2: drop pattern-completion echoes already fresh on Stage; else attach as zero-U companion.
                if (
                    not is_deep_recall
                    and stage_union_str.strip()
                    and not (focus_vec is not None and not focus_query)
                    and keyword_relevance(chosen.text, stage_union_str) >= _COMPLEMENT_OVERLAP_THRESHOLD
                ):
                    _emit_mem_diag(emit_now, "suppressed_stage_overlap", chosen_id=chosen.entry_id)
                    return

                emit_u0 = 0.68 if is_deep_recall else 0.0
                formatted = _format_memory_echo(chosen.text, chosen.event, emit_now)
                echo_payload: dict[str, Any] = {
                    "text": formatted,
                    "raw_text": chosen.text,
                    "entry_id": chosen.entry_id,
                    "score": round(chosen.score, 4),
                    "margin": round(eff_margin, 4),
                    "echo_mode": "deep_recall" if is_deep_recall else "pattern_completion",
                    "reply_to": focus_id,
                }
                if chosen.meta.get("archive_id"):
                    echo_payload["archive_id"] = chosen.meta["archive_id"]
                env = self.emit(
                    SignalKind.MEMORY_ECHO,
                    echo_payload,
                    p0=0.70,
                    u0=emit_u0,
                    tau_p_ms=20_000.0,
                    tau_r_ms=1000.0,
                    kappa=0.0,
                    tau_u_ms=1500.0,
                    anchor_id=focus_id,
                )
                _emit_mem_diag(
                    emit_now,
                    "emitted_episodic",
                    chosen_id=chosen.entry_id,
                    emitted_signal_id=env.signal_id,
                    u0_val=emit_u0,
                )
                # Queue for prudent retrieval reinforcement (NO unconditional touch() here).
                ent_ids = tuple(chosen.event.entities) if chosen.event is not None else ()
                self._pending_reinforcements.append(
                    _PendingReinforcement(
                        entry_id=chosen.entry_id,
                        fact=chosen.text,
                        entity_ids=ent_ids,
                        echo_signal_id=env.signal_id,
                        emitted_ms=emit_now,
                    )
                )
                return

            assert chosen_archive is not None
            rec_key, arc_id, body_text, arc_created_ms = chosen_archive
            last_rec = self._last_recalled_ms.get(rec_key)
            if last_rec is not None and 0 <= (emit_now - last_rec) < self.refractory_ms:
                _emit_mem_diag(emit_now, "recheck_ineligible", chosen_id=arc_id)
                return
            norm_body = _normalize_text(body_text)
            if norm_body:
                last_txt = self._last_recalled_ms.get(f"text:{norm_body}")
                if last_txt is not None and 0 <= (emit_now - last_txt) < self.refractory_ms:
                    _emit_mem_diag(emit_now, "recheck_ineligible", chosen_id=arc_id)
                    return
            self._last_recalled_ms[rec_key] = emit_now
            if norm_body:
                self._last_recalled_ms[f"text:{norm_body}"] = emit_now

            # Revive archived memory back into the active episodic pool.
            revived_id = await self.store.add(
                body_text,
                {
                    "created_ms": arc_created_ms or emit_now,
                    "last_active_ms": emit_now,
                    "archive_id": arc_id,
                    "source_signal_id": focus_id,
                    "source_signal_ids": [focus_id],
                },
            )
            fake_ev = EpisodicEvent(event_id=revived_id, created_ms=arc_created_ms, fact=body_text)
            formatted = _format_memory_echo(body_text, fake_ev, emit_now)
            echo_payload = {
                "text": formatted,
                "raw_text": body_text,
                "archive_id": arc_id,
                "deep_recall": True,
                "echo_mode": "deep_recall",
                "reply_to": focus_id,
            }
            if spread_edge_note:
                echo_payload["graph_path"] = spread_edge_note
            env = self.emit(
                SignalKind.MEMORY_ECHO,
                echo_payload,
                p0=0.70,
                u0=0.68,
                tau_p_ms=20_000.0,
                tau_r_ms=1000.0,
                kappa=0.0,
                tau_u_ms=1500.0,
                anchor_id=focus_id,
            )
            _emit_mem_diag(
                emit_now,
                "emitted_archive",
                chosen_id=arc_id,
                emitted_signal_id=env.signal_id,
                u0_val=0.68,
            )
            if revived_id:
                self._pending_reinforcements.append(
                    _PendingReinforcement(
                        entry_id=revived_id,
                        fact=body_text,
                        entity_ids=tuple(guide_entity_ids),
                        echo_signal_id=env.signal_id,
                        emitted_ms=emit_now,
                    )
                )

        ctx.spawn(_retrieve())

    def export_sleep_candidates(
        self,
        now_ms: int | None = None,
        *,
        min_reinforce_count: int = 2,
        min_graph_confidence: float = 0.75,
    ) -> dict[str, Any]:
        """Read-only export of high-value episodic events and stable graph facts for sleep consolidation."""
        t = self.ctx.now_ms() if now_ms is None else int(now_ms)
        list_fn = getattr(self.store, "list_events", None)
        events = list_fn(t) if callable(list_fn) else []
        episodic_out = [
            {
                "event_id": ev.event_id,
                "created_ms": int(ev.created_ms),
                "channel": ev.channel,
                "entities": list(ev.entities),
                "fact": ev.fact,
                "tone": ev.tone,
                "reinforce_count": int(ev.reinforce_count),
                "stability_ms": float(ev.stability_ms),
                "archive_id": ev.archive_id,
            }
            for ev in events
            if int(ev.reinforce_count) >= int(min_reinforce_count) or ev.seeded
        ]
        return {
            "episodic_events": episodic_out,
            "graph_knowledge": self.graph.export_stable_knowledge(
                min_confidence=min_graph_confidence,
                now_ms=t,
            ),
        }


__all__ = [
    "ConsolidationResult",
    "DEFAULT_STABILITY_MS",
    "DraftEpisodicEvent",
    "EmbeddingMemoryStore",
    "EntityKnowledgeGraph",
    "EntityUpdate",
    "EpisodeConsolidator",
    "EpisodicEvent",
    "EpisodicSearchOutcome",
    "KeywordMemoryStore",
    "LLMConsolidator",
    "MAX_STABILITY_MS",
    "MemoryHit",
    "MemoryStore",
    "MemorySubsystem",
    "RETENTION_FLOOR",
    "RawEpisodeItem",
    "RuleConsolidator",
    "SEEDED_STABILITY_MS",
    "_EMBEDDING_MERGE_THRESHOLD",
    "_KEYWORD_MERGE_THRESHOLD",
    "_bigram_jaccard",
    "_char_bigrams",
    "_cosine",
    "_normalize_text",
]

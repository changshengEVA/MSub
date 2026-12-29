"""Deterministic VirtualClock tests for Phase 3: startup latency, EpisodicStore, EntityKnowledgeGraph, Consolidator, and three-mode retrieval."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from msub.contracts import SignalKind
from msub.core import UnconsciousContainer, VirtualClock
from msub.subsystems import (
    ActionSubsystem,
    ReasoningSubsystem,
    DriveSubsystem,
    EmbeddingMemoryStore,
    EntityKnowledgeGraph,
    InMemoryArchiveStore,
    KeywordMemoryStore,
    MemorySubsystem,
    RawEpisodeItem,
    RecordingBackend,
    RuleConsolidator,
    TextSensorySubsystem,
)
from msub.subsystems.memory import _format_memory_echo
from msub.subsystems.memory_episodic import EpisodicEvent


class _FakeEmbedClient:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self._mapping[t]) for t in texts]


class _ScriptedBackend:
    def __init__(self, scripts: list[str]) -> None:
        self._scripts = list(scripts)
        self.requests: list[Any] = []

    async def stream(self, request):
        idx = len(self.requests)
        self.requests.append(request)
        if idx < len(self._scripts):
            yield self._scripts[idx]


# 1. Startup latency coalescing + Route B entity disambiguation + 10-min cooldown
def test_startup_latency_coalesces_entity_cognition_echo() -> None:
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    graph = EntityKnowledgeGraph()
    graph.upsert_entity(
        "qq_user:10001",
        "主人",
        "person",
        aliases=["思妹饭Month3Day3"],
        trust_tier="owner_direct",
        now_ms=0,
    )
    graph.set_attribute(
        "qq_user:10001",
        "当前项目",
        "调试 MSub",
        trust_tier="owner_direct",
        evidence_ids=["mem:seed1"],
        now_ms=0,
    )
    memory = MemorySubsystem(
        KeywordMemoryStore(),
        graph=graph,
        min_latency_ms=800,
        entity_mention_cooldown_ms=10 * 60_000,
    )
    backend = RecordingBackend(chunks=["<thought>认出思妹饭是主人了。</thought>"])
    cons = ReasoningSubsystem(backend, startup_latency_ms=250)
    container = UnconsciousContainer(clock, [sensory, memory, cons])

    sensory.ingest(
        "群友提到思妹饭Month3Day3刚才说了个想法",
        stimulus_kind="dialog",
        origin="im_qq_g897265756",
        extra_payload={"platform": "qq", "channel_scope": "group", "sender_name": "路人甲", "sender_role": "member", "mentioned_self": True},
    )
    # At +10ms consciousness must still be in pending-start (NOT streaming yet), while entity echo already fired!
    clock.advance_to(10)
    assert cons.is_pending_start is True
    assert cons.is_streaming is False
    assert len(backend.requests) == 0

    # At +400ms startup latency expires -> exactly ONE LLM call, ZERO STREAM_INTERRUPTED!
    clock.advance_to(400)
    assert len(backend.requests) == 1
    assert not any(r.event_type == "STREAM_INTERRUPTED" for r in container.trace.records)

    req_user = backend.requests[0].messages[1]["content"]
    assert "思妹饭Month3Day3刚才说了个想法" in req_user
    assert "实体认知" in req_user
    assert "调试 MSub" in req_user

    # Mentioning the same entity again within 10 minutes emits ZERO duplicate entity cognition echoes.
    entity_echoes_before = [
        r for r in container.trace.records
        if r.event_type == "SIGNAL_EMITTED"
        and r.data.get("kind") == "memory_echo"
        and r.data.get("payload", {}).get("echo_mode") == "entity_cognition"
    ]
    assert len(entity_echoes_before) == 1

    clock.advance_to(60_000)
    sensory.ingest(
        "思妹饭Month3Day3又说话了",
        stimulus_kind="dialog",
        origin="im_qq_g897265756",
        extra_payload={"platform": "qq", "channel_scope": "group", "sender_name": "路人乙", "sender_role": "member", "mentioned_self": True},
    )
    clock.advance_to(62_000)
    entity_echoes_after = [
        r for r in container.trace.records
        if r.event_type == "SIGNAL_EMITTED"
        and r.data.get("kind") == "memory_echo"
        and r.data.get("payload", {}).get("echo_mode") == "entity_cognition"
    ]
    assert len(entity_echoes_after) == 1


# 2. Storage iron rule, trust-tier anti-poisoning, superseded_by evolution, persistence
def test_entity_knowledge_graph_rules_anti_poisoning_and_evolution(tmp_path: Path) -> None:
    kg_path = tmp_path / "knowledge_graph.json"
    graph = EntityKnowledgeGraph(path=kg_path)

    # Events are strictly forbidden as nodes in the entity graph.
    with pytest.raises(ValueError):
        graph.upsert_entity("ev:1", "今天下了雨", "event")

    graph.upsert_entity("qq_user:10001", "思妹饭", "person", aliases=["主人"], trust_tier="owner_direct", now_ms=100)

    # Writes without evidence_ids pointing to an EpisodicEvent are rejected.
    with pytest.raises(ValueError):
        graph.set_attribute("qq_user:10001", "城市", "成都", trust_tier="owner_direct", evidence_ids=[])

    a1 = graph.set_attribute(
        "qq_user:10001", "城市", "成都", trust_tier="owner_direct", evidence_ids=["mem:1"], now_ms=100
    )
    assert a1 is not None and a1.confidence == pytest.approx(0.90)

    # Unverified group chatter CANNOT overwrite a high-confidence owner attribute or bind protected aliases.
    bad = graph.set_attribute(
        "qq_user:10001", "城市", "火星", trust_tier="group_unverified", evidence_ids=["mem:2"], now_ms=200
    )
    assert bad is None
    graph.upsert_entity("qq_user:20002", "路人", "person", aliases=["主人"], trust_tier="group_unverified", now_ms=200)
    assert "主人" not in graph.get_node("qq_user:20002").aliases  # type: ignore[union-attr]

    # Unverified single-claim attribute starts <= 0.25 and decays away when uncorroborated.
    weak = graph.set_attribute(
        "qq_user:20002", "自称", "外星人", trust_tier="group_unverified", evidence_ids=["mem:3"], now_ms=200
    )
    assert weak is not None and weak.confidence <= 0.25
    assert graph.format_disambiguation_echo("qq_user:20002", min_confidence=0.60, now_ms=200) == ""

    # High-confidence attribute change marks the old entry superseded_by (non-destructive evolution).
    a2 = graph.set_attribute(
        "qq_user:10001", "城市", "上海", trust_tier="owner_direct", evidence_ids=["mem:4"], now_ms=500
    )
    assert a2 is not None
    assert a1.superseded_by == a2.attr_id
    view = graph.query_1hop("qq_user:10001", min_confidence=0.60, now_ms=500)
    assert view is not None
    assert [(a.key, a.value) for a in view.attributes] == [("城市", "上海")]

    # Reload from atomic JSON persistence.
    reloaded = EntityKnowledgeGraph(path=kg_path)
    assert reloaded.get_node("qq_user:10001") is not None
    r_view = reloaded.query_1hop("qq_user:10001", min_confidence=0.60, now_ms=500)
    assert r_view is not None and [(a.key, a.value) for a in r_view.attributes] == [("城市", "上海")]


# 3. Information-gain consolidation: placeholder silence dropped, silent substantive fact kept, tool merged
def test_rule_consolidator_information_gain_and_tool_synthesis() -> None:
    consolidator = RuleConsolidator()

    # 3a. 20 placeholders + repeated silent thoughts -> ZERO events stored.
    noise_items = [
        RawEpisodeItem(
            timestamp_ms=i * 1000,
            signal_id=f"sensory_text:{i}",
            kind=SignalKind.SENSORY_ONSET,
            text="[动画表情]" if i % 2 == 0 else "[图片]",
            urgency_u=0.58,
            is_unclosed=False,
            stimulus_kind="env",
            origin="im_qq_g1",
            channel_scope="group",
        )
        for i in range(20)
    ]
    noise_items.append(
        RawEpisodeItem(
            timestamp_ms=21_000,
            signal_id="cons:1",
            kind=SignalKind.THOUGHT,
            text="保持沉默。",
            urgency_u=0.45,
            is_unclosed=False,
        )
    )
    res_noise = asyncio.run(consolidator.consolidate(noise_items))
    assert res_noise.events == []
    assert res_noise.entity_updates == []

    # 3b. Complete silence on an important external owner fact -> STILL consolidated!
    silent_important = [
        RawEpisodeItem(
            timestamp_ms=1_000,
            signal_id="sensory_text:100",
            kind=SignalKind.SENSORY_ONSET,
            text="明早九点半要提交架构评审材料",
            urgency_u=0.85,
            is_unclosed=False,
            stimulus_kind="dialog",
            origin="im_qq",
            channel_scope="private",
            platform="qq",
            sender_id="10001",
            sender_name="思妹饭",
            sender_role="owner",
        ),
        RawEpisodeItem(
            timestamp_ms=1_200,
            signal_id="cons:100",
            kind=SignalKind.THOUGHT,
            text="记下了，暂不回复。",
            urgency_u=0.45,
            is_unclosed=False,
        ),
    ]
    res_imp = asyncio.run(consolidator.consolidate(silent_important))
    assert len(res_imp.events) == 1
    assert "架构评审材料" in res_imp.events[0].fact
    assert any(u.entity_id == "qq_user:10001" and u.trust_tier == "owner_direct" for u in res_imp.entity_updates)

    # 3c. Tool call + tool return inside MemorySubsystem: tool command does NOT trigger retrieval,
    #     and IS consolidated with the return into a single objective fact.
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    store = KeywordMemoryStore()
    archive = InMemoryArchiveStore()
    memory = MemorySubsystem(store, archive=archive, episode_settle_ms=10_000)
    cons = ReasoningSubsystem(
        _ScriptedBackend([
            '<volition tool="gmail_search">Offer</volition>',
            "<thought>没有找到新的 Offer 邮件。</thought>",
        ]),
        startup_latency_ms=0,
    )
    action = ActionSubsystem(
        tool_result_sink=lambda tn, rt, m: sensory.ingest(
            f"（工具返回 · {tn}）{rt}",
            stimulus_kind="tool",
            extra_payload={"reply_to": m.get("focus_id", "")},
        )
    )

    async def _gmail_search(q: str, _meta: dict[str, Any]) -> str:
        await clock.sleep(50)
        return f"搜索 {q}：未找到新邮件"

    action.register_tool("gmail_search", _gmail_search)
    container = UnconsciousContainer(clock, [sensory, memory, cons, action])

    sensory.ingest("帮我查查邮箱有没有新 Offer", stimulus_kind="dialog", origin="im_qq")
    clock.advance_to(20_000)

    # No memory_echo should be triggered by the outbound tool command.
    assert not any(
        r.event_type == "SIGNAL_EMITTED" and r.data.get("kind") == "memory_echo"
        for r in container.trace.records
    )
    assert any("gmail_search" in ev.fact and "未找到新邮件" in ev.fact for ev in store.list_events())


# 4. Margin peak-sharpness gate & third-person past-tense formatting
def test_margin_gate_blocks_flat_noise_and_formats_past_tense(tmp_path: Path) -> None:
    def _ortho_vec(c: float, axis: int) -> list[float]:
        # Orthogonal basis across axes 1..4 so events remain distinct (< 0.88 merge threshold)
        # while sharing exact cosine `c` with the flat query [1, 0, 0, 0, 0].
        vec = [0.0] * 5
        vec[0] = c
        vec[axis] = math.sqrt(max(0.0, 1.0 - c * c))
        return vec

    client = _FakeEmbedClient({
        "主人在私聊提醒你未接视觉看不见图片": _ortho_vec(0.58, 1),
        "事件B": _ortho_vec(0.55, 2),
        "事件C": _ortho_vec(0.55, 3),
        "事件D": _ortho_vec(0.54, 4),
        "泛化平顶查询": [1.0, 0.0, 0.0, 0.0, 0.0],
        "精准特异性线索": [0.0, 1.0, 0.0, 0.0, 0.0],
    })
    store = EmbeddingMemoryStore(client, path=tmp_path / "entries.jsonl")

    async def _seed() -> None:
        await store.add_event("主人在私聊提醒你未接视觉看不见图片", created_ms=0, channel="im_qq", seeded=True)
        await store.add_event("事件B", created_ms=0, channel="im_qq", seeded=True)
        await store.add_event("事件C", created_ms=0, channel="im_qq", seeded=True)
        await store.add_event("事件D", created_ms=0, channel="im_qq", seeded=True)

    asyncio.run(_seed())

    # Flat query: top1=0.58, background_median=0.55, margin=0.03 < 0.08 -> blocked!
    flat = asyncio.run(store.search_with_stats("泛化平顶查询", k=5))
    assert flat.pool_size == 4
    assert flat.top1_score == pytest.approx(0.58, abs=1e-4)
    assert flat.background_median == pytest.approx(0.55, abs=1e-4)
    assert flat.margin < store.default_min_margin

    # Test MemorySubsystem blocks flat echo cleanly.
    clock = VirtualClock(40 * 60_000)
    sensory = TextSensorySubsystem()
    memory = MemorySubsystem(store, min_latency_ms=100, min_margin=0.08)
    container = UnconsciousContainer(clock, [sensory, memory])
    sensory.ingest("泛化平顶查询", stimulus_kind="dialog", origin="im_qq")
    clock.run_for(500)
    assert not any(
        r.event_type == "SIGNAL_EMITTED" and r.data.get("kind") == "memory_echo"
        for r in container.trace.records
    )

    # Specific query (high top1=0.72, low background median=0.45) emits formatted past-tense MEMORY_ECHO!
    ev0 = store.list_events()[0]
    ev0.embedding = [1.0, 0.0, 0.0, 0.0, 0.0]
    for idx, ev in enumerate(store.list_events()[1:], start=2):
        ev.embedding = _ortho_vec(0.45, idx)
    client._mapping["精准特异性线索"] = _ortho_vec(0.72, 1)
    clock.advance_to(45 * 60_000)
    sensory.ingest("精准特异性线索", stimulus_kind="dialog", origin="im_qq")
    clock.run_for(500)

    echoes = [
        r for r in container.trace.records
        if r.event_type == "SIGNAL_EMITTED" and r.data.get("kind") == "memory_echo"
    ]
    assert len(echoes) == 1
    assert echoes[0].data["payload"]["text"].startswith("（记忆回声 · 约45分钟前 · QQ私聊）")
    assert "未接视觉看不见图片" in echoes[0].data["payload"]["text"]

    # Direct formatter check.
    fake_ev = EpisodicEvent(event_id="mem:x", created_ms=0, fact="测试事件", channel="im_qq")
    assert _format_memory_echo("测试事件", fake_ev, 40 * 60_000) == "（记忆回声 · 约40分钟前 · QQ私聊）测试事件"


# 5. Prudent retrieval reinforcement + 2-hop deep recall + sleep export
def test_prudent_reinforcement_2hop_deep_recall_and_sleep_export() -> None:
    # 5a. Ignored echo does NOT reinforce; adopted echo DOES reinforce (+stability_ms * 1.35) and exports!
    clock = VirtualClock(0)
    sensory = TextSensorySubsystem()
    store = KeywordMemoryStore()
    graph = EntityKnowledgeGraph()
    graph.upsert_entity("qq_user:10001", "思妹饭", "person", trust_tier="owner_direct", now_ms=0)
    graph.upsert_entity("topic:msub", "MSub", "concept", trust_tier="owner_direct", now_ms=0)
    eid = asyncio.run(
        store.add_event(
            "思妹饭正在调试 MSub 记忆图谱模块",
            created_ms=0,
            channel="im_qq",
            entities=["qq_user:10001", "topic:msub"],
            seeded=True,
        )
    )
    graph.set_relation(
        "qq_user:10001", "正在开发", "topic:msub", trust_tier="owner_direct", evidence_ids=[eid], now_ms=0
    )

    backend = _ScriptedBackend([
        "<thought>完全不相干的想法。</thought>",
        "<thought>嗯，先听着。</thought>",
        "<thought>先等等看。</thought>",
        '<volition channel="im_qq">我记得思妹饭确实在调试 MSub 记忆图谱模块。</volition>',
    ])
    cons = ReasoningSubsystem(backend, startup_latency_ms=0)
    memory = MemorySubsystem(store, graph=graph, min_latency_ms=100, refractory_ms=1_000)
    UnconsciousContainer(clock, [sensory, cons, memory])

    ev = store.get_event(eid)
    assert ev is not None
    orig_stab = ev.stability_ms
    orig_rc = ev.reinforce_count

    clock.advance_to(10_000)
    sensory.ingest("MSub 记忆图谱", stimulus_kind="dialog", origin="im_qq")
    clock.advance_to(12_000)
    # Consciousness emitted an unrelated thought -> MUST NOT reinforce yet!
    assert ev.reinforce_count == orig_rc
    assert ev.stability_ms == pytest.approx(orig_stab)

    # Advance past the 60s reinforcement window & stage decay so the second echo and adopting thought both broadcast.
    clock.advance_to(80_000)
    sensory.ingest("记得 MSub 记忆图谱模块吗？", stimulus_kind="dialog", origin="im_qq")
    clock.advance_to(82_000)
    assert ev.reinforce_count == orig_rc + 1
    assert ev.stability_ms == pytest.approx(orig_stab * 1.35)

    exported = memory.export_sleep_candidates(now_ms=clock.now_ms(), min_reinforce_count=2, min_graph_confidence=0.75)
    assert any(row["event_id"] == eid for row in exported["episodic_events"])
    assert exported["graph_knowledge"]

    # 5b. Nocturnal Drive wakes with 2-hop graph spread + ArchiveStore deep recall.
    clock2 = VirtualClock(0)
    archive2 = InMemoryArchiveStore()
    store2 = KeywordMemoryStore()
    graph2 = EntityKnowledgeGraph()
    graph2.upsert_entity("qq_user:10001", "思妹饭", "person", trust_tier="owner_direct", now_ms=0)
    graph2.upsert_entity("topic:msub", "MSub", "concept", trust_tier="owner_direct", now_ms=0)
    graph2.upsert_entity("topic:sqlite", "SQLite档案", "concept", trust_tier="owner_direct", now_ms=0)
    graph2.set_relation("qq_user:10001", "开发", "topic:msub", trust_tier="owner_direct", evidence_ids=["e1"], now_ms=0)
    graph2.set_relation("topic:msub", "使用", "topic:sqlite", trust_tier="owner_direct", evidence_ids=["e2"], now_ms=0)
    asyncio.run(archive2.write_memo("SQLite档案支持中文FTS5全文检索", created_ms=0))

    memory2 = MemorySubsystem(store2, graph=graph2, archive=archive2, min_latency_ms=100)
    drive2 = DriveSubsystem()
    c2 = UnconsciousContainer(clock2, [memory2, drive2])
    drive2.add("思妹饭的进度怎么样", last_fired_offset_ms=6 * 3_600_000)
    clock2.run_for(5_000)

    deep_echoes = [
        r for r in c2.trace.records
        if r.event_type == "SIGNAL_EMITTED"
        and r.data.get("kind") == "memory_echo"
        and r.data.get("payload", {}).get("deep_recall") is True
    ]
    assert deep_echoes
    assert "FTS5" in deep_echoes[0].data["payload"]["text"]


# 6. Backward-compatible loading of legacy v1 entries.jsonl
def test_legacy_v1_entries_jsonl_migration(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "entries.jsonl"
    legacy_row = {
        "entry_id": "emb:7",
        "text": "老版本保存的一条重要记忆",
        "embedding": [1.0, 0.0, 0.0],
        "meta": {"created_ms": 12345, "reinforce_count": 3, "seeded": True},
    }
    jsonl_path.write_text(json.dumps(legacy_row, ensure_ascii=False) + "\n", encoding="utf-8")

    client = _FakeEmbedClient({"新版本记忆": [0.0, 1.0, 0.0]})
    store = EmbeddingMemoryStore(client, path=jsonl_path)
    events = store.list_events()
    assert len(events) == 1
    assert events[0].event_id == "emb:7"
    assert events[0].fact == "老版本保存的一条重要记忆"
    assert events[0].channel == ""
    assert events[0].entities == []
    assert events[0].reinforce_count == 3
    assert events[0].seeded is True

    # Adding a new event continues sequence numbering cleanly from emb:8.
    new_id = asyncio.run(store.add_event("新版本记忆", created_ms=20_000, channel="im_qq"))
    assert new_id == "emb:8"

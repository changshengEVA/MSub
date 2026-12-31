"""Event-boundary raw buffer and constructive consolidators (Rule + LLM) for MemorySubsystem v2."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import re
from typing import Any, Protocol
from urllib.parse import urlsplit

from msub.adapters.config import Endpoint
from msub.adapters.http_json import post_json
from msub.contracts.signals import SignalKind
from msub.subsystems.memory_graph import VALID_ENTITY_TYPES

_LEADING_WRAP_RE = re.compile(r"^[（(][^）)]{1,28}[）)]\s*")
_QUOTE_PREFIX_RE = re.compile(r"^(?:\[引用「.*?」\]\s*)+")
_BRACKET_TOKEN_RE = re.compile(r"\[[^\]]{1,16}\]")
_NON_CONTENT_RE = re.compile(r"[\s，。！？、；：:\"'“”‘’（）()\[\]{}<>『』,.!?;\\/\-—…·~～]+")
_TOOL_WRAP_RE = re.compile(r"^（工具返回\s*·\s*[^）]+）\s*")
_GROUP_ORIGIN_RE = re.compile(r"_g\d+", re.IGNORECASE)
_PERCEPTUAL_SAMPLING_TOOLS = frozenset({"gaze"})


def _residual_content(text: str) -> str:
    """Generic structural residual after stripping wrapper tags, bracket placeholders, and punctuation."""
    s = _LEADING_WRAP_RE.sub("", str(text or "").strip())
    s = _QUOTE_PREFIX_RE.sub("", s)
    s = _BRACKET_TOKEN_RE.sub("", s)
    s = _NON_CONTENT_RE.sub("", s)
    return s


def _has_information_gain(text: str, *, min_len: int = 4, min_unique: int = 3) -> bool:
    res = _residual_content(text)
    if len(res) < min_len:
        return False
    return len(set(res.lower())) >= min_unique


def _is_group_origin(origin: str, channel_scope: str) -> bool:
    if channel_scope:
        return channel_scope.lower() == "group"
    return bool(_GROUP_ORIGIN_RE.search(str(origin or "")))


@dataclass(frozen=True)
class RawEpisodeItem:
    """Single raw broadcast item captured before natural event-boundary consolidation."""

    timestamp_ms: int
    signal_id: str
    kind: SignalKind
    text: str
    urgency_u: float
    is_unclosed: bool
    stimulus_kind: str = ""
    origin: str = ""
    channel_scope: str = ""
    platform: str = ""
    sender_id: str = ""
    sender_name: str = ""
    sender_role: str = ""
    tool: str = ""
    failed: bool = False
    interrupted: bool = False


@dataclass(frozen=True)
class DraftEpisodicEvent:
    """Constructed objective third-person event awaiting episodic persistence."""

    fact: str
    channel: str = ""
    entities: tuple[str, ...] = ()
    tone: str = ""
    created_ms: int = 0
    source_signal_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityUpdate:
    """Stable entity/alias/attribute/relation increment extracted alongside episodic events."""

    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...] = ()
    attr_key: str = ""
    attr_value: str = ""
    rel: str = ""
    target_id: str = ""
    trust_tier: str = "group_unverified"
    confidence: float | None = None


@dataclass(frozen=True)
class ConsolidationResult:
    """Dual-track output of an episode consolidator (0..N events, 0..M graph updates)."""

    events: list[DraftEpisodicEvent] = field(default_factory=list)
    entity_updates: list[EntityUpdate] = field(default_factory=list)


class EpisodeConsolidator(Protocol):
    """Pluggable asynchronous consolidator turning a raw episode into objective facts & entity updates."""

    async def consolidate(
        self,
        items: Sequence[RawEpisodeItem],
        *,
        recent_facts: Sequence[str] = (),
    ) -> ConsolidationResult: ...


def _primary_channel(items: Sequence[RawEpisodeItem]) -> str:
    for it in items:
        if it.origin:
            return it.origin
    for it in items:
        if it.stimulus_kind and it.stimulus_kind not in ("tool", "system"):
            return it.stimulus_kind
    return items[0].stimulus_kind if items else ""


def _build_entity_updates_from_items(items: Sequence[RawEpisodeItem]) -> list[EntityUpdate]:
    updates: list[EntityUpdate] = []
    seen_ids: set[str] = set()
    for it in items:
        if it.kind != SignalKind.SENSORY_ONSET or not it.sender_id:
            continue
        is_grp = _is_group_origin(it.origin, it.channel_scope)
        plat = it.platform or "ext"
        eid = f"{plat}_user:{it.sender_id}"
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        if it.sender_role == "owner":
            aliases: list[str] = ["主人"]
            if it.sender_name and it.sender_name != "主人":
                aliases.append(it.sender_name)
            updates.append(
                EntityUpdate(
                    entity_id=eid,
                    canonical_name=it.sender_name or "主人",
                    entity_type="person",
                    aliases=tuple(aliases),
                    attr_key="身份",
                    attr_value="主人",
                    trust_tier="owner_direct",
                    confidence=0.90,
                )
            )
            if not is_grp and it.origin:
                updates.append(
                    EntityUpdate(
                        entity_id=eid,
                        canonical_name=it.sender_name or "主人",
                        entity_type="person",
                        attr_key="私聊通道",
                        attr_value=it.origin,
                        trust_tier="owner_direct",
                        confidence=0.90,
                    )
                )
        elif not is_grp:
            updates.append(
                EntityUpdate(
                    entity_id=eid,
                    canonical_name=it.sender_name or it.sender_id,
                    entity_type="person",
                    aliases=(it.sender_name,) if it.sender_name else (),
                    trust_tier="contact_direct",
                    confidence=0.65,
                )
            )
        else:
            # Unverified single group speaker gets low initial trust tier (cannot pollute graph).
            updates.append(
                EntityUpdate(
                    entity_id=eid,
                    canonical_name=it.sender_name or it.sender_id,
                    entity_type="person",
                    aliases=(it.sender_name,) if it.sender_name else (),
                    trust_tier="group_unverified",
                    confidence=0.25,
                )
            )
    return updates


def _dedup_against_recent(fact: str, recent_facts: Sequence[str]) -> bool:
    norm_f = _residual_content(fact).lower()
    if not norm_f:
        return True
    for rec in recent_facts:
        if norm_f == _residual_content(rec).lower():
            return True
    return False


class RuleConsolidator:
    """Deterministic zero-I/O information-gain consolidator (safe under VirtualClock)."""

    async def consolidate(
        self,
        items: Sequence[RawEpisodeItem],
        *,
        recent_facts: Sequence[str] = (),
    ) -> ConsolidationResult:
        if not items:
            return ConsolidationResult()

        primary_ch = _primary_channel(items)
        end_ms = items[-1].timestamp_ms
        all_sids = tuple(dict.fromkeys(it.signal_id for it in items if it.signal_id))

        tool_calls = [
            it for it in items
            if it.kind == SignalKind.VOLITION and it.tool and it.tool not in _PERCEPTUAL_SAMPLING_TOOLS
        ]
        tool_returns = [
            it for it in items
            if it.kind == SignalKind.SENSORY_ONSET
            and it.stimulus_kind == "tool"
            and not any(
                it.text.startswith(f"（工具返回 · {t}）") or it.text.startswith(f"(工具返回 · {t})")
                for t in _PERCEPTUAL_SAMPLING_TOOLS
            )
        ]
        speech_volitions = [
            it for it in items if it.kind == SignalKind.VOLITION and not it.tool
        ]
        external_sensory = [
            it
            for it in items
            if it.kind == SignalKind.SENSORY_ONSET and it.stimulus_kind not in ("tool",)
        ]
        open_thoughts = [
            it
            for it in items
            if it.kind == SignalKind.THOUGHT and it.is_unclosed and _has_information_gain(it.text)
        ]
        closed_intentions = [
            it for it in items if it.kind == SignalKind.EPISODIC_INTENTION
        ]

        # Information-gain gate (zero business-string blacklists).
        substantive_external = [
            it
            for it in external_sensory
            if _has_information_gain(it.text, min_len=4, min_unique=3)
            and (
                it.urgency_u >= 0.72
                or it.sender_role == "owner"
                or it.stimulus_kind in ("work", "system")
            )
        ]
        substantive_speech = [
            it for it in speech_volitions if _has_information_gain(it.text, min_len=2, min_unique=2)
        ]
        has_tool_activity = bool(tool_calls or tool_returns)

        if not (
            substantive_external
            or substantive_speech
            or open_thoughts
            or has_tool_activity
            or closed_intentions
        ):
            return ConsolidationResult(events=[], entity_updates=[])

        entity_updates = _build_entity_updates_from_items(items)
        entity_ids = tuple(dict.fromkeys(u.entity_id for u in entity_updates))

        events: list[DraftEpisodicEvent] = []
        seen_facts: set[str] = set()

        def _push_event(fact: str, *, ch: str = primary_ch, sids: Sequence[str] = all_sids) -> None:
            clean = re.sub(r"\s+", " ", str(fact or "").strip())
            if not clean:
                return
            if len(clean) > 240:
                clean = clean[:239] + "…"
            norm = _residual_content(clean).lower()
            if not norm or norm in seen_facts or _dedup_against_recent(clean, recent_facts):
                return
            seen_facts.add(norm)
            events.append(
                DraftEpisodicEvent(
                    fact=clean,
                    channel=ch,
                    entities=entity_ids,
                    tone="",
                    created_ms=end_ms,
                    source_signal_ids=tuple(dict.fromkeys(sids)),
                )
            )

        # 1. Combine tool calls with their corresponding tool returns into single compact objective facts.
        if tool_returns:
            call_desc = ""
            if tool_calls:
                tc = tool_calls[0]
                arg = _residual_content(tc.text)
                call_desc = (
                    f"调用工具 {tc.tool}（参数：{tc.text.strip()}）"
                    if arg
                    else f"调用工具 {tc.tool}"
                )
            for tr in tool_returns:
                raw_ret = _TOOL_WRAP_RE.sub("", tr.text).strip()
                meaningful_lines = [
                    re.sub(r"\s+", " ", ln).strip()
                    for ln in raw_ret.splitlines()
                    if len(_residual_content(ln)) >= 4
                ]
                compact_ret = " | ".join(meaningful_lines) if meaningful_lines else re.sub(r"\s+", " ", raw_ret).strip()
                if not _has_information_gain(compact_ret, min_len=2, min_unique=2):
                    continue
                if len(compact_ret) > 200:
                    compact_ret = compact_ret[:199] + "…"
                if "\n" in raw_ret:
                    fact_ret = f"{call_desc}，返回摘要：{compact_ret}" if call_desc else f"收到工具返回摘要：{compact_ret}"
                else:
                    fact_ret = f"{call_desc}，返回：{compact_ret}" if call_desc else f"收到工具返回：{compact_ret}"
                _push_event(fact_ret, sids=(*[tc.signal_id for tc in tool_calls], tr.signal_id))
        elif tool_calls:
            for tc in tool_calls:
                arg = tc.text.strip()
                fact_tc = f"调用工具 {tc.tool}（参数：{arg}）" if arg else f"调用工具 {tc.tool}"
                _push_event(fact_tc, sids=(tc.signal_id,))

        # 2. Construct concise objective narrative for external events + agent response/silence.
        summary_parts: list[str] = []
        for it in substantive_external:
            if it.sender_role == "owner":
                who = "主人"
            elif it.sender_name:
                who = it.sender_name
            else:
                who = "对方"
            clean_txt = _LEADING_WRAP_RE.sub("", it.text).strip()
            if clean_txt:
                summary_parts.append(f"{who}：{clean_txt}")
        for it in closed_intentions:
            clean_txt = _LEADING_WRAP_RE.sub("", it.text).strip()
            if clean_txt:
                summary_parts.append(f"事项进展：{clean_txt}")
        for it in open_thoughts:
            clean_txt = _LEADING_WRAP_RE.sub("", it.text).strip()
            if clean_txt:
                summary_parts.append(f"挂念：{clean_txt}")
        for it in substantive_speech:
            clean_txt = _LEADING_WRAP_RE.sub("", it.text).strip()
            if clean_txt:
                summary_parts.append(f"你回应：{clean_txt}")

        if summary_parts:
            # Skip emitting a redundant combined line when tool returns already captured everything.
            if not (tool_returns and not substantive_external and not closed_intentions and not open_thoughts):
                dedup_parts = list(dict.fromkeys(summary_parts))
                _push_event("；".join(dedup_parts))

        if not events:
            return ConsolidationResult(events=[], entity_updates=[])
        return ConsolidationResult(events=events, entity_updates=entity_updates)


class LLMConsolidator:
    """Asynchronous constructive consolidator using an LLM endpoint with RuleConsolidator fallback."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        fallback: EpisodeConsolidator | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._fallback = fallback if fallback is not None else RuleConsolidator()

    async def consolidate(
        self,
        items: Sequence[RawEpisodeItem],
        *,
        recent_facts: Sequence[str] = (),
    ) -> ConsolidationResult:
        if not items:
            return ConsolidationResult()

        # Fast zero-network information-gain pre-filter (zero business-string blacklists).
        if not any(_has_information_gain(it.text, min_len=3, min_unique=2) for it in items):
            return ConsolidationResult(events=[], entity_updates=[])

        raw_lines: list[str] = []
        for it in items:
            who = it.sender_name or it.sender_role or it.kind.value
            if it.sender_role == "owner" and it.sender_name:
                who = f"{it.sender_name}(主人)"
            ch = it.origin or it.stimulus_kind or "local"
            extra = f" [tool={it.tool}]" if it.tool else ""
            if it.failed:
                extra += " [failed]"
            raw_lines.append(f"- [{it.timestamp_ms}ms | {ch} | {it.kind.value} | {who}]{extra} {it.text}")

        recent_block = (
            "\n".join(f"- {f}" for f in recent_facts[-3:])
            if recent_facts
            else "（无）"
        )
        system_msg = (
            "你是长期记忆巩固器。把本段交互原料提炼为纯净的【客观第三人称情景事件】和【稳定实体图谱增量】。\n"
            "严格规则：\n"
            "1. 信息增益门控：若仅为无意义表情/占位符、引用表情/图片占位符、重复决定沉默、常规客套寒暄、无新事实的重试报错、"
            "单纯报道未挂载视觉无法看图/表情而保持沉默、外显发送失败的传输错误码反馈（如 result/错误码 120）、"
            "群聊中未对主体说且主体未成功参与发言的日常复读玩梗、"
            "纯屏幕区域画面变化/像素帧差、输入法候选框闪烁、gaze 视线移动采样动作、邮件页脚免责声明/退订套话，"
            "均属无长期记忆价值的过程噪音，必须输出空数组 {\"events\":[],\"entity_updates\":[]}。\n"
            "2. 即使主体全程沉默，只要外界出现了新事实、约定或重要关系变化，也必须提炼为客观事件。\n"
            "3. 若出现 tool 调用指令与工具返回，必须合并转述为一条客观事实（例如“你调用 gmail_search 查询 Offer，返回未找到新邮件”）。\n"
            "4. events.fact 必须使用第三人称客观过去时陈述，情绪/语气分离到 tone 字段。\n"
            "5. 存储铁律：entity_updates 只输出稳定的实体（person/self/channel/concept）、别名、属性或稳定关系，严禁把临时事件塞进 entity_updates。\n"
            "6. 来源可信度：主人/系统实证用 owner_direct 或 system_verified；普通群友单次说法用 group_unverified（置信度<=0.25）。\n"
            "只输出合法 JSON 对象："
            '{"events":[{"fact":"...","channel":"...","entities":["..."],"tone":""}],'
            '"entity_updates":[{"entity_id":"...","canonical_name":"...","entity_type":"person|self|channel|concept",'
            '"aliases":[],"attr_key":"","attr_value":"","rel":"","target_id":"","trust_tier":"owner_direct|group_unverified|contact_direct|system_verified","confidence":0.8}]}'
        )
        user_msg = (
            f"【最近已巩固事件（避免重复）】\n{recent_block}\n\n"
            f"【本段原始原料】\n" + "\n".join(raw_lines)
        )
        body: dict[str, Any] = {
            "model": self._endpoint.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        if (urlsplit(self._endpoint.base_url).hostname or "").lower() == "api.deepseek.com":
            body["thinking"] = {"type": "disabled"}

        try:
            resp = await post_json(self._endpoint, "chat/completions", body)
            choices = resp.get("choices")
            if not isinstance(choices, list) or not choices:
                return await self._fallback.consolidate(items, recent_facts=recent_facts)
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = str(msg.get("content", "")).strip() if isinstance(msg, dict) else ""
            start = content.find("{")
            end = content.rfind("}")
            if start < 0 or end <= start:
                return await self._fallback.consolidate(items, recent_facts=recent_facts)
            parsed = json.loads(content[start : end + 1])
            if not isinstance(parsed, dict):
                return await self._fallback.consolidate(items, recent_facts=recent_facts)

            primary_ch = _primary_channel(items)
            end_ms = items[-1].timestamp_ms
            all_sids = tuple(dict.fromkeys(it.signal_id for it in items if it.signal_id))

            events: list[DraftEpisodicEvent] = []
            for raw_ev in parsed.get("events") or ():
                if not isinstance(raw_ev, dict):
                    continue
                fact = str(raw_ev.get("fact") or "").strip()
                if not fact or _dedup_against_recent(fact, recent_facts):
                    continue
                ch = str(raw_ev.get("channel") or primary_ch).strip().lower()
                ents = tuple(
                    str(e).strip() for e in (raw_ev.get("entities") or ()) if str(e).strip()
                )
                tone = str(raw_ev.get("tone") or "").strip()
                events.append(
                    DraftEpisodicEvent(
                        fact=fact[:240],
                        channel=ch,
                        entities=ents,
                        tone=tone[:40],
                        created_ms=end_ms,
                        source_signal_ids=all_sids,
                    )
                )

            entity_updates: list[EntityUpdate] = []
            for raw_up in parsed.get("entity_updates") or ():
                if not isinstance(raw_up, dict):
                    continue
                eid = str(raw_up.get("entity_id") or "").strip()
                cname = str(raw_up.get("canonical_name") or "").strip()
                etype = str(raw_up.get("entity_type") or "").strip().lower()
                if not eid or not cname or etype not in VALID_ENTITY_TYPES:
                    continue
                conf_raw = raw_up.get("confidence")
                conf = float(conf_raw) if isinstance(conf_raw, (int, float)) else None
                entity_updates.append(
                    EntityUpdate(
                        entity_id=eid,
                        canonical_name=cname[:64],
                        entity_type=etype,
                        aliases=tuple(
                            str(a).strip() for a in (raw_up.get("aliases") or ()) if str(a).strip()
                        )[:8],
                        attr_key=str(raw_up.get("attr_key") or "").strip()[:32],
                        attr_value=str(raw_up.get("attr_value") or "").strip()[:120],
                        rel=str(raw_up.get("rel") or "").strip()[:32],
                        target_id=str(raw_up.get("target_id") or "").strip(),
                        trust_tier=str(raw_up.get("trust_tier") or "group_unverified").strip().lower(),
                        confidence=conf,
                    )
                )

            if not events:
                return ConsolidationResult(events=[], entity_updates=[])
            return ConsolidationResult(events=events, entity_updates=entity_updates)
        except Exception:
            return await self._fallback.consolidate(items, recent_facts=recent_facts)

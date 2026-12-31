"""Two-stage local autonomous relevance scoring and closure judgment for subsystems."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any, Protocol
from urllib.parse import urlsplit

from msub.adapters.config import Endpoint
from msub.adapters.http_json import post_json
from msub.contracts.signals import SignalKind

_LEADING_TAG_RE = re.compile(r"^[（(][^）)]{1,12}[）)]\s*")
_NON_WORD_RE = re.compile(r"[\s，。！？、；：:\"'“”‘’（）()\[\]{}<>『』,.!?;\\/\-—…·]+")
_STOP_CHARS = frozenset("的了呢吗吧啊呀哦嗯着过是在有和与把被就也都还很太更这那我你他她它们")

_UNRESOLVED_MARKERS = (
    "还没",
    "尚未",
    "没着落",
    "未完成",
    "没搞定",
    "没回音",
    "不知道",
    "怎么",
    "？",
    "?",
)

_RESOLVED_MARKERS = (
    "搞定",
    "完成",
    "做完",
    "办妥",
    "解决了",
    "已解决",
    "着落了",
    "有着落",
    "拿到offer",
    "拿到了offer",
    "批下来",
    "定下来",
    "已经发",
    "已发",
    "对比完",
    "对比好",
    "处理完",
    "不用了",
    "取消",
)


def _clean_text(text: str) -> str:
    s = _LEADING_TAG_RE.sub("", str(text or "").strip())
    s = _NON_WORD_RE.sub("", s).lower()
    return "".join(ch for ch in s if ch not in _STOP_CHARS)


def _bigrams(clean: str) -> set[str]:
    if not clean:
        return set()
    if len(clean) == 1:
        return {clean}
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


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


def keyword_relevance(concern_text: str, candidate_text: str) -> float:
    """Asymmetric recall-oriented lexical relevance between a concern and broadcast evidence."""
    cc = _clean_text(concern_text)
    cx = _clean_text(candidate_text)
    if not cc or not cx:
        return 0.0
    bc = _bigrams(cc)
    bx = _bigrams(cx)
    uc = set(cc)
    ux = set(cx)
    b_hit = len(bc & bx) / max(1, len(bc))
    u_hit = len(uc & ux) / max(1, len(uc))
    return 0.6 * b_hit + 0.4 * u_hit


class RelevanceScorer(Protocol):
    """Stage-1 local relevance gate filtering unrelated broadcasts cheaply."""

    threshold: float

    async def score(self, concern_text: str, candidate_text: str) -> float: ...


class KeywordRelevanceScorer:
    """Deterministic zero-I/O lexical scorer (safe under VirtualClock)."""

    def __init__(self, threshold: float = 0.30) -> None:
        self.threshold = float(threshold)

    async def score(self, concern_text: str, candidate_text: str) -> float:
        return keyword_relevance(concern_text, candidate_text)


class EmbeddingRelevanceScorer:
    """Async embedding cosine scorer with query cache and lexical fallback on API errors."""

    def __init__(self, client: Any, threshold: float = 0.48) -> None:
        self._client = client
        self.threshold = float(threshold)
        self._cache: dict[str, list[float]] = {}

    async def _embed(self, text: str) -> list[float]:
        clean = str(text or "").strip()
        cached = self._cache.get(clean)
        if cached is not None:
            return cached
        vectors = await self._client.embed([clean])
        vec = [float(v) for v in vectors[0]]
        if len(self._cache) > 256:
            self._cache.pop(next(iter(self._cache)))
        self._cache[clean] = vec
        return vec

    async def score(self, concern_text: str, candidate_text: str) -> float:
        lex = keyword_relevance(concern_text, candidate_text)
        try:
            v1 = await self._embed(concern_text)
            v2 = await self._embed(candidate_text)
            cos = _cosine(v1, v2)
            return max(lex, cos)
        except Exception:
            return lex

    async def score_vector(
        self,
        concern_text: str,
        candidate_text: str,
        candidate_vec: Sequence[float],
    ) -> float:
        lex = keyword_relevance(concern_text, candidate_text) if candidate_text else 0.0
        try:
            v_concern = await self._embed(concern_text)
            v_cand = [float(v) for v in candidate_vec]
            if len(v_concern) != len(v_cand) or not v_cand:
                return lex
            cos = _cosine(v_concern, v_cand)
            return max(lex, cos)
        except Exception:
            return lex


async def score_with_optional_vector(
    scorer: RelevanceScorer,
    concern_text: str,
    candidate_text: str,
    candidate_vec: Sequence[float] | None = None,
) -> float:
    """Score relevance using a precomputed shared-space vector when supported."""
    if candidate_vec is not None and hasattr(scorer, "score_vector"):
        return await scorer.score_vector(concern_text, candidate_text, candidate_vec)  # type: ignore[attr-defined]
    return await scorer.score(concern_text, candidate_text)


class ClosureJudge(Protocol):
    """Stage-2 confirmation gate deciding whether broadcast evidence resolves a concern."""

    async def is_resolved(
        self,
        concern_text: str,
        evidence_text: str,
        evidence_kind: SignalKind,
    ) -> bool: ...


class RuleClosureJudge:
    """Deterministic zero-I/O closure judge (safe under VirtualClock)."""

    async def is_resolved(
        self,
        concern_text: str,
        evidence_text: str,
        evidence_kind: SignalKind,
    ) -> bool:
        del concern_text, evidence_kind
        norm = str(evidence_text or "").strip().lower().replace(" ", "")
        if not norm:
            return False
        if any(marker in norm for marker in _UNRESOLVED_MARKERS):
            return False
        return any(marker in norm for marker in _RESOLVED_MARKERS)


class LLMClosureJudge:
    """Lightweight async YES/NO LLM judge with RuleClosureJudge fallback on failure."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        fallback: ClosureJudge | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._fallback = fallback if fallback is not None else RuleClosureJudge()

    async def is_resolved(
        self,
        concern_text: str,
        evidence_text: str,
        evidence_kind: SignalKind,
    ) -> bool:
        system_msg = (
            "你是一个严格的二元判定器。判断下面的【广播证据】是否明确表明【未竟事项】"
            "已经达成、办妥、解决或明确取消。"
            "仅提及该事项、表达焦虑、计划去做或部分讨论，必须回答 NO。"
            "只输出一个英文单词：YES 或 NO。"
        )
        user_msg = (
            f"【未竟事项】：{concern_text}\n"
            f"【证据类型】：{evidence_kind.value}\n"
            f"【广播证据】：{evidence_text}"
        )
        body: dict[str, Any] = {
            "model": self._endpoint.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 16,
        }
        if (urlsplit(self._endpoint.base_url).hostname or "").lower() == "api.deepseek.com":
            body["thinking"] = {"type": "disabled"}

        try:
            resp = await post_json(self._endpoint, "chat/completions", body)
            choices = resp.get("choices")
            if not isinstance(choices, list) or not choices:
                return await self._fallback.is_resolved(concern_text, evidence_text, evidence_kind)
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = str(msg.get("content", "")).strip() if isinstance(msg, dict) else ""
            if not content:
                return await self._fallback.is_resolved(concern_text, evidence_text, evidence_kind)
            first = re.split(r"[\s.,!?;:，。！？；：]+", content.upper(), maxsplit=1)[0]
            return first == "YES"
        except Exception:
            return await self._fallback.is_resolved(concern_text, evidence_text, evidence_kind)


@dataclass(frozen=True)
class ExtractedIntention:
    """Candidate episodic intention extracted autonomously from a broadcast."""

    goal: str
    cue: str | None = None


_CUE_INTENTION_RE = re.compile(
    r"(?:等一下|待会|一会儿|回头|看到|遇到|碰到)(?P<cue>[^，,。！？?!]{1,16}?)(?:时|的时候|后)?[,，]?\s*(?:记得|请)?(?:提醒我|告诉我|发给|转告|问一下)(?P<obj>[^。！？?!]{1,36})"
)
_TASK_REQUEST_RE = re.compile(
    r"(?:麻烦(?:你)?|请(?:你)?|能不能帮我|可以帮我|帮我)\s*(?P<verb>找找|找一下|查找|查一下|查查|搜一下|搜索|检索|对比一下|对比|整理一下|整理|总结一下|总结|分析一下|分析|写一下|写个|查|找)(?P<obj>[^。！？?!；;]{2,40})"
)
_COMMIT_INTENTION_RE = re.compile(
    r"(?:稍后|待会|回头|等下|一会|先去)(?:帮(?:你|他|对方))?(?P<verb>查找|查一下|找找|搜索|检索|对比|整理|跟进|提醒|确认)(?P<obj>[^。！？?!；;]{2,36})"
)
_INTENTION_HINT_RE = re.compile(
    r"(?:帮我|麻烦|请|能不能|可以帮|提醒我|告诉我|转告|发给|待会|等一下|一会儿|稍后|回头|等下|一会|先去|看到|遇到|碰到|查找|找找|找一下|查一下|查查|搜索|搜一下|检索|对比|整理|总结|分析|写一下|写个|跟进|确认)"
)


def has_intention_hint(text: str) -> bool:
    """Fast lexical pre-filter indicating whether text may introduce a new intention."""
    return bool(_INTENTION_HINT_RE.search(str(text or "")))
_GENERIC_OBJ_WORDS = frozenset({"看看", "看看吧", "一下", "忙", "看", "事", "事情", "这个", "那个", "它"})
_TRAILING_PARTICLES_RE = re.compile(r"[\s，,。！？?!；;吧呢啊吗呀啦哈]+$")


def _clean_goal_fragment(raw: str) -> str:
    return _TRAILING_PARTICLES_RE.sub("", str(raw or "").strip())


class IntentionExtractor(Protocol):
    """Pluggable autonomous extractor identifying new unclosed episodic intentions."""

    async def extract(
        self,
        text: str,
        kind: SignalKind,
        payload: Mapping[str, Any],
    ) -> ExtractedIntention | None: ...


class RuleIntentionExtractor:
    """Deterministic zero-I/O intention extractor (safe under VirtualClock)."""

    async def extract(
        self,
        text: str,
        kind: SignalKind,
        payload: Mapping[str, Any],
    ) -> ExtractedIntention | None:
        clean = str(text or "").strip()
        if len(clean) < 4:
            return None
        if payload.get("withdrawn") or payload.get("tool"):
            return None

        if kind == SignalKind.SENSORY_ONSET:
            stim_kind = str(payload.get("stimulus_kind") or "").strip().lower()
            if stim_kind != "dialog":
                return None
            # Ignore unaddressed public group messages from non-owners.
            scope = str(payload.get("channel_scope") or "").strip().lower()
            role = str(payload.get("sender_role") or "").strip().lower()
            if scope == "group" and role != "owner" and not bool(payload.get("mentioned_self")):
                return None

            m_cue = _CUE_INTENTION_RE.search(clean)
            if m_cue:
                cue = _clean_goal_fragment(m_cue.group("cue"))
                obj = _clean_goal_fragment(m_cue.group("obj"))
                if cue and len(obj) >= 2:
                    return ExtractedIntention(goal=f"提醒：{obj}", cue=cue)

            m_task = _TASK_REQUEST_RE.search(clean)
            if m_task:
                verb = _clean_goal_fragment(m_task.group("verb"))
                obj = _clean_goal_fragment(m_task.group("obj"))
                if len(obj) >= 2 and obj not in _GENERIC_OBJ_WORDS:
                    return ExtractedIntention(goal=f"{verb}{obj}")
            return None

        if kind in (SignalKind.THOUGHT, SignalKind.VOLITION):
            m_com = _COMMIT_INTENTION_RE.search(clean)
            if m_com:
                verb = _clean_goal_fragment(m_com.group("verb"))
                obj = _clean_goal_fragment(m_com.group("obj"))
                if len(obj) >= 2 and obj not in _GENERIC_OBJ_WORDS:
                    return ExtractedIntention(goal=f"{verb}{obj}")
            return None

        return None


class LLMIntentionExtractor:
    """Lightweight async LLM intention extractor with pre-filter and rule fallback."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        fallback: IntentionExtractor | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._fallback = fallback if fallback is not None else RuleIntentionExtractor()

    async def extract(
        self,
        text: str,
        kind: SignalKind,
        payload: Mapping[str, Any],
    ) -> ExtractedIntention | None:
        clean = str(text or "").strip()
        if len(clean) < 4 or payload.get("withdrawn") or payload.get("tool"):
            return None
        if kind == SignalKind.SENSORY_ONSET and str(payload.get("stimulus_kind") or "").strip().lower() != "dialog":
            return None
        if not _INTENTION_HINT_RE.search(clean):
            return None

        scope = str(payload.get("channel_scope") or "").strip().lower()
        role = str(payload.get("sender_role") or "").strip().lower()
        if kind == SignalKind.SENSORY_ONSET and scope == "group" and role != "owner" and not bool(payload.get("mentioned_self")):
            return None

        system_msg = (
            "判断下面的广播文本是否产生了一条明确的【新的未完成在途事项】（如请求帮忙查找/对比/整理/稍后提醒，或主体承诺稍后去查/跟进）。"
            "日常闲聊、问候、已完成陈述、情绪感叹、无具体对象的模糊话语必须输出 NONE。"
            "若有明确事项，严格输出两行：\nGOAL: 简短动宾目标（<=24字）\nCUE: 可选触发词（无则留空）"
        )
        user_msg = f"【来源类型】：{kind.value}\n【内容】：{clean}"
        body: dict[str, Any] = {
            "model": self._endpoint.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 64,
        }
        if (urlsplit(self._endpoint.base_url).hostname or "").lower() == "api.deepseek.com":
            body["thinking"] = {"type": "disabled"}

        try:
            resp = await post_json(self._endpoint, "chat/completions", body)
            choices = resp.get("choices")
            if not isinstance(choices, list) or not choices:
                return await self._fallback.extract(text, kind, payload)
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = str(msg.get("content", "")).strip() if isinstance(msg, dict) else ""
            if not content:
                return await self._fallback.extract(text, kind, payload)
            if content.upper().startswith("NONE"):
                return None
            goal = ""
            cue = ""
            for raw_line in content.splitlines():
                line = raw_line.strip()
                if line.upper().startswith("GOAL:"):
                    goal = line.split(":", 1)[1].strip()
                elif line.upper().startswith("CUE:"):
                    cue = line.split(":", 1)[1].strip()
            if not goal:
                return None
            return ExtractedIntention(goal=goal[:48], cue=cue[:24] or None)
        except Exception:
            return await self._fallback.extract(text, kind, payload)

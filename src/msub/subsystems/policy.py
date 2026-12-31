"""PolicySubsystem: dormant behavioral constraints and short-term avoidance experiences."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Protocol
from urllib.parse import urlsplit

from msub.adapters.config import Endpoint
from msub.adapters.http_json import post_json
from msub.contracts.clock import RuntimeContext
from msub.contracts.media import DEFAULT_PERCEPT_REGISTRY
from msub.contracts.signals import BroadcastPacket, SignalEnvelope, SignalKind
from msub.core.dynamics import P_MIN, kappa_at
from msub.subsystems.base import BaseSubsystem
from msub.subsystems.resolution import (
    KeywordRelevanceScorer,
    RelevanceScorer,
    score_with_optional_vector,
)

# Strictly between P_MIN (0.02) and U_floor (0.12) so dormant rules persist without self-firing
# and never block IDLE_SLEEP.
DEFAULT_LATENT_KAPPA: float = 0.05
DEFAULT_CONSTRAINT_TAU_KAPPA_MS: float = 6 * 3_600_000.0
DEFAULT_EXPERIENCE_TAU_KAPPA_MS: float = 30 * 60_000.0
DEFAULT_REFRACTORY_MS: int = 20_000
_INTERVENTION_U0: float = 0.90

_GROUP_ID_HINT_RE = re.compile(r"_g\d+", re.IGNORECASE)
_POLICY_HINT_RE = re.compile(
    r"(?:别|不要|不准|禁止|暂停|先别|切勿|可以|允许|恢复|取消|解除|不用|作废)"
)
_SALIENT_STAGE_P: float = 0.30

_LIFT_EXPLICIT_CH_RE = re.compile(
    r"(?:现在)?(?:可以|允许|恢复)(?:在|去|往|向)\s*([a-z][a-z0-9_.-]{2,31})\s*(?:里|中)?(?:正常)?(?:说话|发言|回复|发消息)"
)
_LIFT_GROUP_RE = re.compile(
    r"(?:现在)?(?:可以|允许|恢复)(?:在|去|往|向)(?:这个|那个|该)?群(?:里|聊|中)?(?:正常)?(?:说话|发言|回复|发消息)"
    r"|不用(?:再)?(?:禁止|限制)(?:在)?群(?:里|聊)?(?:说话|发言)"
    r"|(?:取消|解除).{0,6}群.{0,6}(?:禁言|限制|禁令)"
)
_LIFT_GENERAL_RE = re.compile(
    r"(?:取消|解除|不用遵守|作废)(?:刚才|之前)?(?:那条)?(?:规则|限制|约束|要求|禁令)"
)

_BAN_EXPLICIT_CH_RE = re.compile(
    r"(?:别|不要|不准|禁止|暂停|别再|先别)(?:再)?(?:在|去|往|向)\s*([a-z][a-z0-9_.-]{2,31})\s*(?:里|中)?(?:说话|发言|回复|发消息)"
)
_BAN_GROUP_RE = re.compile(
    r"(?:别|不要|不准|禁止|暂停|别再|先别)(?:再)?(?:在|去|往|向)(?:这个|那个|该)?群(?:里|聊|中)?(?:说话|发言|回复|发消息)"
)
_BAN_GENERAL_RE = re.compile(
    r"(?:别|不要|不准|禁止|切勿|别再)(?P<verb>假装|编造|提起|提到|透露|泄露|谈论|评价)(?P<obj>[^，,。！？?!；;]{2,28})"
)

_COMPLIANCE_MARKERS = (
    "不说话",
    "保持沉默",
    "不回",
    "不发",
    "忍住",
    "别在群",
    "不要在群",
    "不能在群",
    "没在群",
    "不在群",
    "受阻",
    "禁言",
    "撤回",
    "咽回",
    "先沉默",
    "不假装",
    "看不到",
    "无法查看",
    "不透露",
    "不提",
)
_SPEAK_INTENT_MARKERS = (
    "回复",
    "说一句",
    "发一句",
    "插一句",
    "发言",
    "发消息",
    "回他",
    "回她",
    "回一下",
    "搭话",
    "接话",
    "发到",
    "发往",
)


def _is_group_channel(
    channel_id: str,
    reality_state: Mapping[str, Any] | None = None,
) -> bool:
    ch = str(channel_id or "").strip().lower()
    if not ch:
        return False
    if isinstance(reality_state, Mapping):
        ch_meta = reality_state.get("channel_meta")
        if isinstance(ch_meta, Mapping):
            meta = ch_meta.get(ch)
            if isinstance(meta, Mapping):
                scope = str(meta.get("scope") or "").strip().lower()
                if scope:
                    return scope == "group"
    return bool(_GROUP_ID_HINT_RE.search(ch))


def _channel_matches_scope(
    target_ch: str,
    scope_channel: str | None,
    scope_type: str | None,
    reality_state: Mapping[str, Any] | None = None,
) -> bool:
    clean_target = str(target_ch or "").strip().lower()
    if not clean_target:
        return False
    if scope_channel:
        return clean_target == scope_channel.strip().lower()
    if scope_type == "group":
        return _is_group_channel(clean_target, reality_state)
    if scope_type == "private":
        return not _is_group_channel(clean_target, reality_state)
    return False


def _extract_cues(raw: str) -> tuple[str, ...]:
    clean = re.sub(r"[\s，,。！？?!；;的了吗呢啊吧]+", "", str(raw or "").strip())
    if not clean:
        return ()
    cues = [clean]
    if len(clean) > 4:
        for i in range(0, len(clean) - 1, 2):
            tok = clean[i : i + 2]
            if len(tok) == 2 and tok not in cues:
                cues.append(tok)
    return tuple(cues[:6])


def _is_authorized_for_constraint(
    kind: SignalKind,
    payload: Mapping[str, Any],
    reality_state: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Enforce source authority to prevent group prompt-injection into PolicySubsystem."""
    if kind != SignalKind.SENSORY_ONSET:
        return False, ""
    stim_kind = str(payload.get("stimulus_kind") or "").strip().lower()
    if stim_kind != "dialog":
        return False, ""
    role = str(payload.get("sender_role") or "").strip().lower()
    scope = str(payload.get("channel_scope") or "").strip().lower()
    origin = str(payload.get("origin") or "").strip().lower()

    if role == "owner":
        return True, "owner"
    is_group = scope == "group" or _is_group_channel(origin, reality_state)
    if is_group:
        return False, ""
    # Private/local dialog channel (not a public group non-owner or external mail).
    if role in ("member", "external_mail", "vip_mail"):
        return False, ""
    return True, "dialog"


@dataclass(frozen=True)
class ExtractedPolicy:
    """Candidate rule addition or lift extracted from an authorized broadcast."""

    action: str  # "add" | "lift"
    rule: str
    scope_channel: str | None = None
    scope_type: str | None = None
    action_ban: str = "general"  # "speak" | "general"
    kind: str = "constraint"  # "constraint" | "experience"
    trigger_cues: tuple[str, ...] = ()


class PolicyExtractor(Protocol):
    """Pluggable extractor converting authorized broadcasts into policy additions or lifts."""

    async def extract(
        self,
        text: str,
        payload: Mapping[str, Any],
    ) -> ExtractedPolicy | None: ...


class RulePolicyExtractor:
    """Deterministic zero-I/O policy extractor (safe under VirtualClock)."""

    async def extract(
        self,
        text: str,
        payload: Mapping[str, Any],
    ) -> ExtractedPolicy | None:
        del payload
        clean = str(text or "").strip()
        if len(clean) < 4:
            return None

        # 1. Lift instructions first (so "现在可以在群里说话了" lifts rather than adds).
        m_lift_ch = _LIFT_EXPLICIT_CH_RE.search(clean)
        if m_lift_ch:
            ch = m_lift_ch.group(1).strip().lower()
            return ExtractedPolicy(
                action="lift",
                rule=f"解除对 {ch} 的发言限制",
                scope_channel=ch,
                action_ban="speak",
            )
        if _LIFT_GROUP_RE.search(clean):
            return ExtractedPolicy(
                action="lift",
                rule="解除群聊发言限制",
                scope_type="group",
                action_ban="speak",
            )
        if _LIFT_GENERAL_RE.search(clean):
            return ExtractedPolicy(
                action="lift",
                rule="解除先前行为约束",
                action_ban="general",
            )

        # 2. Channel / group speak bans.
        m_ban_ch = _BAN_EXPLICIT_CH_RE.search(clean)
        if m_ban_ch:
            ch = m_ban_ch.group(1).strip().lower()
            return ExtractedPolicy(
                action="add",
                rule=f"不要在 {ch} 里发言",
                scope_channel=ch,
                action_ban="speak",
                kind="constraint",
            )
        if _BAN_GROUP_RE.search(clean):
            return ExtractedPolicy(
                action="add",
                rule="不要在群聊里发言",
                scope_type="group",
                action_ban="speak",
                kind="constraint",
            )

        # 3. General behavioral constraints.
        m_gen = _BAN_GENERAL_RE.search(clean)
        if m_gen:
            verb = m_gen.group("verb").strip()
            obj = m_gen.group("obj").strip()
            if len(obj) >= 2:
                return ExtractedPolicy(
                    action="add",
                    rule=f"不要{verb}{obj}",
                    action_ban="general",
                    kind="constraint",
                    trigger_cues=_extract_cues(obj),
                )

        return None


class LLMPolicyExtractor:
    """Lightweight async LLM policy extractor with rule pre-filter and fallback."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        fallback: PolicyExtractor | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._fallback = fallback if fallback is not None else RulePolicyExtractor()

    async def extract(
        self,
        text: str,
        payload: Mapping[str, Any],
    ) -> ExtractedPolicy | None:
        clean = str(text or "").strip()
        if len(clean) < 4 or not _POLICY_HINT_RE.search(clean):
            return None

        # Always let deterministic explicit channel/group rules win immediately.
        rule_hit = await self._fallback.extract(clean, payload)
        if rule_hit is not None:
            return rule_hit

        system_msg = (
            "你是一个行为准则提取器。判断下面的授权对话是否包含明确的【新行为约束/禁忌】或【解除先前的约束】。"
            "如果不是规则/约束/解除指令，输出 NONE。"
            "如果是，仅输出单行 JSON："
            '{"action":"add"|"lift","rule":"简洁客观陈述","scope_channel":null|"通道ID",'
            '"scope_type":null|"group"|"private","action_ban":"speak"|"general","trigger_cues":["词"]}'
        )
        body: dict[str, Any] = {
            "model": self._endpoint.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": clean},
            ],
            "temperature": 0.0,
            "max_tokens": 120,
        }
        if (urlsplit(self._endpoint.base_url).hostname or "").lower() == "api.deepseek.com":
            body["thinking"] = {"type": "disabled"}

        try:
            resp = await post_json(self._endpoint, "chat/completions", body)
            choices = resp.get("choices")
            if not isinstance(choices, list) or not choices:
                return None
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = str(msg.get("content", "")).strip() if isinstance(msg, dict) else ""
            if not content or content.upper().startswith("NONE"):
                return None
            start = content.find("{")
            end = content.rfind("}")
            if start < 0 or end <= start:
                return None
            parsed = json.loads(content[start : end + 1])
            action = str(parsed.get("action") or "").strip().lower()
            rule = str(parsed.get("rule") or "").strip()
            if action not in ("add", "lift") or not rule:
                return None
            scope_ch = str(parsed.get("scope_channel") or "").strip().lower() or None
            scope_type_raw = str(parsed.get("scope_type") or "").strip().lower()
            scope_type = scope_type_raw if scope_type_raw in ("group", "private") else None
            ban_raw = str(parsed.get("action_ban") or "general").strip().lower()
            action_ban = "speak" if ban_raw == "speak" else "general"
            raw_cues = parsed.get("trigger_cues")
            cues = (
                tuple(str(c).strip() for c in raw_cues if str(c).strip())[:6]
                if isinstance(raw_cues, list)
                else ()
            )
            return ExtractedPolicy(
                action=action,
                rule=rule[:80],
                scope_channel=scope_ch,
                scope_type=scope_type,
                action_ban=action_ban,
                kind="constraint",
                trigger_cues=cues,
            )
        except Exception:
            return await self._fallback.extract(clean, payload)


class ConflictJudge(Protocol):
    """Stage-2 conflict verifier distinguishing topic mention from actual rule violation."""

    async def is_conflict(
        self,
        policy_payload: Mapping[str, Any],
        focus_kind: SignalKind,
        focus_payload: Mapping[str, Any],
        focus_text: str,
        reality_state: Mapping[str, Any] | None = None,
    ) -> bool: ...


class RuleConflictJudge:
    """Deterministic zero-I/O conflict verifier (safe under VirtualClock)."""

    @staticmethod
    def check_sync(
        policy_payload: Mapping[str, Any],
        focus_kind: SignalKind,
        focus_payload: Mapping[str, Any],
        focus_text: str,
        reality_state: Mapping[str, Any] | None = None,
    ) -> bool:
        action_ban = str(policy_payload.get("action_ban") or "general").strip().lower()
        scope_ch = str(policy_payload.get("scope_channel") or "").strip().lower() or None
        scope_type = str(policy_payload.get("scope_type") or "").strip().lower() or None
        clean_text = str(focus_text or "").strip()

        if action_ban == "speak":
            if focus_kind == SignalKind.VOLITION:
                if focus_payload.get("tool") or focus_payload.get("withdrawn"):
                    return False
                target_ch = str(focus_payload.get("channel") or "").strip().lower()
                return _channel_matches_scope(target_ch, scope_ch, scope_type, reality_state)

            if focus_kind == SignalKind.THOUGHT:
                if any(m in clean_text for m in _COMPLIANCE_MARKERS):
                    return False
                mentions_target = False
                if scope_ch and scope_ch in clean_text.lower():
                    mentions_target = True
                elif scope_type == "group" and "群" in clean_text:
                    mentions_target = True
                if not mentions_target:
                    return False
                return any(m in clean_text for m in _SPEAK_INTENT_MARKERS)

            return False

        # General behavioral/topic constraints.
        if any(m in clean_text for m in _COMPLIANCE_MARKERS):
            return False
        if focus_kind == SignalKind.VOLITION and not focus_payload.get("tool"):
            cues = policy_payload.get("trigger_cues") or ()
            if any(str(cue) and str(cue) in clean_text for cue in cues):
                return True
        return False

    async def is_conflict(
        self,
        policy_payload: Mapping[str, Any],
        focus_kind: SignalKind,
        focus_payload: Mapping[str, Any],
        focus_text: str,
        reality_state: Mapping[str, Any] | None = None,
    ) -> bool:
        return self.check_sync(policy_payload, focus_kind, focus_payload, focus_text, reality_state)


class LLMConflictJudge:
    """Async conflict verifier with fast deterministic bypass for channel speak bans."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        fallback: ConflictJudge | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._fallback = fallback if fallback is not None else RuleConflictJudge()

    async def is_conflict(
        self,
        policy_payload: Mapping[str, Any],
        focus_kind: SignalKind,
        focus_payload: Mapping[str, Any],
        focus_text: str,
        reality_state: Mapping[str, Any] | None = None,
    ) -> bool:
        # Zero-latency path for explicit channel speak bans on pending VOLITION.
        if (
            str(policy_payload.get("action_ban") or "").lower() == "speak"
            and focus_kind == SignalKind.VOLITION
        ):
            return RuleConflictJudge.check_sync(
                policy_payload, focus_kind, focus_payload, focus_text, reality_state
            )

        rule = str(policy_payload.get("rule") or "").strip()
        target_ch = str(focus_payload.get("channel") or "").strip().lower()
        system_msg = (
            "你是一个严格的二元冲突判定器。判断下面的【拟执行动作/念头】是否【真正违背】给定【行为准则】。"
            "仅提及该话题、复述规则、向其他允许通道解释情况或表达克制沉默，必须回答 NO。"
            "只输出一个英文单词：YES 或 NO。"
        )
        user_msg = (
            f"【行为准则】：{rule}\n"
            f"【信号类型】：{focus_kind.value}\n"
            f"【目标通道】：{target_ch or '无'}\n"
            f"【内容】：{focus_text}"
        )
        body: dict[str, Any] = {
            "model": self._endpoint.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 8,
        }
        if (urlsplit(self._endpoint.base_url).hostname or "").lower() == "api.deepseek.com":
            body["thinking"] = {"type": "disabled"}

        try:
            short_ep = replace(self._endpoint, timeout=min(float(self._endpoint.timeout), 0.75))
            resp = await post_json(short_ep, "chat/completions", body)
            choices = resp.get("choices")
            if not isinstance(choices, list) or not choices:
                return await self._fallback.is_conflict(
                    policy_payload, focus_kind, focus_payload, focus_text, reality_state
                )
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = str(msg.get("content", "")).strip() if isinstance(msg, dict) else ""
            if not content:
                return await self._fallback.is_conflict(
                    policy_payload, focus_kind, focus_payload, focus_text, reality_state
                )
            first = re.split(r"[\s.,!?;:，。！？；：]+", content.upper(), maxsplit=1)[0]
            return first == "YES"
        except Exception:
            return await self._fallback.is_conflict(
                policy_payload, focus_kind, focus_payload, focus_text, reality_state
            )


class PolicySubsystem(BaseSubsystem):
    """Peer subsystem enforcing dormant behavioral constraints and obstacle avoidance experiences."""

    def __init__(
        self,
        name: str = "policy",
        *,
        scorer: RelevanceScorer | None = None,
        extractor: PolicyExtractor | None = None,
        conflict_judge: ConflictJudge | None = None,
        refractory_ms: int = DEFAULT_REFRACTORY_MS,
        reality_state: Mapping[str, Any] | None = None,
        path: str | Path | None = None,
        wall_clock: Callable[[], int] | None = None,
    ) -> None:
        super().__init__(name)
        self._scorer: RelevanceScorer = scorer if scorer is not None else KeywordRelevanceScorer()
        self._extractor: PolicyExtractor = extractor if extractor is not None else RulePolicyExtractor()
        self._conflict_judge: ConflictJudge = (
            conflict_judge if conflict_judge is not None else RuleConflictJudge()
        )
        self._refractory_ms = max(0, int(refractory_ms))
        self._reality_state: dict[str, Any] = (
            dict(reality_state) if isinstance(reality_state, Mapping) else {}
        )
        self._path: Path | None = Path(path) if path is not None else None
        self._wall_clock: Callable[[], int] | None = wall_clock
        self._loaded_from_disk: bool = False
        self._last_intervened_ms: dict[str, int] = {}
        self._archive_hits: dict[str, dict[str, Any]] = {}

    def bind(self, ctx: RuntimeContext) -> None:
        super().bind(ctx)
        if not self._loaded_from_disk:
            self._loaded_from_disk = True
            self._load_from_disk()

    def _save_to_disk(self, now_ms: int) -> None:
        if self._path is None:
            return
        items: list[dict[str, Any]] = []
        for env in self._store.list_live(now_ms):
            if env.kappa <= 0.0:
                continue
            cur_k = kappa_at(env, now_ms)
            if cur_k <= P_MIN:
                continue
            ep = env.payload if isinstance(env.payload, Mapping) else {}
            clean_kind = "experience" if str(ep.get("kind") or "") == "experience" else "constraint"
            if clean_kind == "experience":
                # Transient delivery-failure circuit breakers are session-only and never persisted.
                continue
            default_tau = DEFAULT_CONSTRAINT_TAU_KAPPA_MS
            items.append(
                {
                    "rule": str(ep.get("rule") or ""),
                    "scope_channel": ep.get("scope_channel"),
                    "scope_type": ep.get("scope_type"),
                    "action_ban": str(ep.get("action_ban") or "general"),
                    "kind": clean_kind,
                    "trigger_cues": list(ep.get("trigger_cues") or ()),
                    "hit_count": int(ep.get("hit_count", 0)),
                    "source_origin": str(ep.get("source_origin") or ""),
                    "authority": str(ep.get("authority") or ""),
                    "kappa": round(max(0.0, min(0.11, float(cur_k))), 6),
                    "tau_kappa_ms": float(default_tau if env.tau_kappa_ms is None else env.tau_kappa_ms),
                }
            )
        payload: dict[str, Any] = {
            "version": 1,
            "saved_sim_ms": int(now_ms),
            "policies": items,
        }
        if self._wall_clock is not None:
            payload["saved_wall_ms"] = int(self._wall_clock())
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError:
            pass

    def _load_from_disk(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(data, Mapping):
            return
        raw_items = data.get("policies")
        if not isinstance(raw_items, list):
            return
        saved_sim_ms = data.get("saved_sim_ms")
        saved_wall_ms = data.get("saved_wall_ms")
        now = self.ctx.now_ms()
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            clean_rule = str(item.get("rule") or "").strip()
            if not clean_rule:
                continue
            clean_ch = str(item.get("scope_channel") or "").strip().lower() or None
            clean_type = str(item.get("scope_type") or "").strip().lower() or None
            clean_ban = "speak" if str(item.get("action_ban") or "").strip().lower() == "speak" else "general"
            clean_kind = "experience" if str(item.get("kind") or "").strip().lower() == "experience" else "constraint"
            if clean_kind == "experience":
                # Never resurrect stale transient delivery-failure experiences from disk.
                continue
            raw_cues = item.get("trigger_cues") or ()
            cues = list(dict.fromkeys(str(c).strip() for c in raw_cues if str(c).strip()))
            hit_count = max(0, int(item.get("hit_count", 0)))
            source_origin = str(item.get("source_origin") or "")
            authority = str(item.get("authority") or "")
            raw_k = max(0.0, min(0.11, float(item.get("kappa", DEFAULT_LATENT_KAPPA))))
            default_tau = DEFAULT_CONSTRAINT_TAU_KAPPA_MS
            tau_k = float(item.get("tau_kappa_ms", default_tau))
            if self._wall_clock is not None and isinstance(saved_wall_ms, (int, float)):
                dt_wall = max(0, int(self._wall_clock()) - int(saved_wall_ms))
                decayed_k = raw_k * math.exp(-dt_wall / tau_k) if tau_k > 0.0 else 0.0
                if decayed_k <= P_MIN:
                    continue
                onset_ms = now
                emit_k = decayed_k
            elif isinstance(saved_sim_ms, (int, float)) and now >= int(saved_sim_ms):
                onset_ms = int(saved_sim_ms)
                decayed_k = raw_k * math.exp(-(now - onset_ms) / tau_k) if tau_k > 0.0 else 0.0
                if decayed_k <= P_MIN:
                    continue
                emit_k = raw_k
            else:
                onset_ms = now
                if raw_k <= P_MIN:
                    continue
                emit_k = raw_k
            payload: dict[str, Any] = {
                "text": f"（准则提醒）{clean_rule}",
                "rule": clean_rule,
                "scope_channel": clean_ch,
                "scope_type": clean_type,
                "action_ban": clean_ban,
                "kind": clean_kind,
                "trigger_cues": cues,
                "hit_count": hit_count,
                "source_origin": source_origin,
                "authority": authority,
            }
            env = self.emit(
                SignalKind.POLICY_SIGNAL,
                payload,
                p0=0.85,
                u0=0.0,
                tau_p_ms=20_000.0,
                tau_r_ms=1_000.0,
                kappa=emit_k,
                tau_kappa_ms=tau_k,
                stage_onset_ms=None,
                onset_ms=onset_ms,
                fired_count=0,
                last_fired_ms=None,
                notify=False,
            )
            if hit_count > 0:
                self._archive_hits[env.signal_id] = {
                    "signal_id": env.signal_id,
                    "rule": clean_rule,
                    "kind": clean_kind,
                    "scope_channel": clean_ch,
                    "scope_type": clean_type,
                    "action_ban": clean_ban,
                    "hit_count": hit_count,
                    "source_origin": source_origin,
                    "authority": authority,
                }

    def clear(self) -> None:
        now = self.ctx.now_ms() if self._ctx is not None else 0
        for env in self._store.all():
            env.kappa = 0.0
        self._last_intervened_ms.clear()
        self._archive_hits.clear()
        self._save_to_disk(now)
        if self._ctx is not None:
            self._ctx.notify_signal_changed()

    def set_reality_state(self, state: Mapping[str, Any] | None) -> None:
        self._reality_state = dict(state) if isinstance(state, Mapping) else {}

    @staticmethod
    def _norm_rule(text: str) -> str:
        return re.sub(r"[\s，。！？、；：:,.!?;…]+", "", str(text or "").lower())

    def add(
        self,
        rule: str,
        *,
        scope_channel: str | None = None,
        scope_type: str | None = None,
        action_ban: str = "general",
        kind: str = "constraint",
        trigger_cues: Sequence[str] = (),
        source_origin: str = "manual",
        authority: str = "owner",
        kappa: float = DEFAULT_LATENT_KAPPA,
        tau_kappa_ms: float | None = None,
    ) -> SignalEnvelope:
        clean_rule = str(rule or "").strip()
        clean_ch = str(scope_channel or "").strip().lower() or None
        clean_type = str(scope_type or "").strip().lower() or None
        clean_ban = "speak" if str(action_ban or "").strip().lower() == "speak" else "general"
        clean_kind = "experience" if str(kind or "").strip().lower() == "experience" else "constraint"
        cues = list(dict.fromkeys(str(c).strip() for c in trigger_cues if str(c).strip()))
        now = self.ctx.now_ms()
        eff_tau_k = (
            (DEFAULT_EXPERIENCE_TAU_KAPPA_MS if clean_kind == "experience" else DEFAULT_CONSTRAINT_TAU_KAPPA_MS)
            if tau_kappa_ms is None
            else float(tau_kappa_ms)
        )

        # Overwrite / refresh duplicate rules in the same domain.
        norm_new = self._norm_rule(clean_rule)
        changed_old = False
        for existing in self._store.list_live(now):
            if existing.kappa <= 0.0:
                continue
            ep = existing.payload if isinstance(existing.payload, Mapping) else {}
            same_speak_scope = (
                clean_ban == "speak"
                and str(ep.get("action_ban") or "") == "speak"
                and str(ep.get("kind") or "") == clean_kind
                and (str(ep.get("scope_channel") or "").strip().lower() or None) == clean_ch
                and (str(ep.get("scope_type") or "").strip().lower() or None) == clean_type
            )
            same_rule = bool(norm_new) and self._norm_rule(str(ep.get("rule") or "")) == norm_new
            if same_speak_scope or same_rule:
                existing.kappa = 0.0
                changed_old = True

        payload: dict[str, Any] = {
            "text": f"（准则提醒）{clean_rule}",
            "rule": clean_rule,
            "scope_channel": clean_ch,
            "scope_type": clean_type,
            "action_ban": clean_ban,
            "kind": clean_kind,
            "trigger_cues": cues,
            "hit_count": 0,
            "source_origin": str(source_origin or ""),
            "authority": str(authority or ""),
        }
        env = self.emit(
            SignalKind.POLICY_SIGNAL,
            payload,
            p0=0.85,
            u0=0.0,
            tau_p_ms=20_000.0,
            tau_r_ms=1_000.0,
            kappa=max(0.0, min(0.11, float(kappa))),
            tau_kappa_ms=eff_tau_k,
            stage_onset_ms=None,
            onset_ms=now,
            fired_count=0,
            last_fired_ms=None,
            notify=True if changed_old else True,
        )
        self._save_to_disk(now)
        return env

    def close(self, signal_id: str) -> bool:
        env = self._store.get(signal_id)
        if env is None:
            return False
        if env.kappa == 0.0:
            return True
        env.kappa = 0.0
        self._save_to_disk(self.ctx.now_ms())
        self.ctx.notify_signal_changed()
        return True

    def lift(
        self,
        *,
        scope_channel: str | None = None,
        scope_type: str | None = None,
        action_ban: str | None = None,
        rule_hint: str | None = None,
    ) -> int:
        now = self.ctx.now_ms()
        clean_ch = str(scope_channel or "").strip().lower() or None
        clean_type = str(scope_type or "").strip().lower() or None
        clean_ban = str(action_ban or "").strip().lower() or None
        norm_hint = self._norm_rule(rule_hint or "")
        closed = 0
        for env in self._store.list_live(now):
            if env.kappa <= 0.0:
                continue
            ep = env.payload if isinstance(env.payload, Mapping) else {}
            if str(ep.get("kind") or "constraint") != "constraint":
                continue
            e_ch = str(ep.get("scope_channel") or "").strip().lower() or None
            e_type = str(ep.get("scope_type") or "").strip().lower() or None
            e_ban = str(ep.get("action_ban") or "general").strip().lower()

            match = False
            if clean_ch and e_ch == clean_ch:
                match = True
            elif clean_type and e_type == clean_type and (not clean_ban or e_ban == clean_ban):
                match = True
            elif not clean_ch and not clean_type and clean_ban == "general":
                match = True
            elif norm_hint and norm_hint in self._norm_rule(str(ep.get("rule") or "")):
                match = True

            if match:
                env.kappa = 0.0
                closed += 1

        if closed:
            self._save_to_disk(now)
            self.ctx.notify_signal_changed()
        return closed

    def export_experiences(self, now_ms: int | None = None) -> list[dict[str, Any]]:
        """Export active and previously hit policy items for future offline consolidation."""
        t = self.ctx.now_ms() if now_ms is None else int(now_ms)
        out: dict[str, dict[str, Any]] = {k: dict(v) for k, v in self._archive_hits.items()}
        for env in self._store.list_live(t):
            if env.kappa <= 0.0:
                continue
            ep = env.payload if isinstance(env.payload, Mapping) else {}
            out[env.signal_id] = {
                "signal_id": env.signal_id,
                "rule": str(ep.get("rule") or ""),
                "kind": str(ep.get("kind") or "constraint"),
                "scope_channel": ep.get("scope_channel"),
                "scope_type": ep.get("scope_type"),
                "action_ban": str(ep.get("action_ban") or "general"),
                "hit_count": int(ep.get("hit_count", 0)),
                "source_origin": str(ep.get("source_origin") or ""),
                "authority": str(ep.get("authority") or ""),
                "active": True,
            }
        return list(out.values())

    def _can_intervene(self, env: SignalEnvelope, now_ms: int, stage_ids: set[str]) -> bool:
        if env.kappa <= 0.0:
            return False
        if env.signal_id in stage_ids:
            return False
        last = self._last_intervened_ms.get(env.signal_id)
        if last is not None and 0 <= (now_ms - last) < self._refractory_ms:
            return False
        return True

    def _fire_intervention(self, env: SignalEnvelope, now_ms: int, ctx: RuntimeContext) -> None:
        env.onset_ms = now_ms
        env.last_fired_ms = None
        env.u0 = _INTERVENTION_U0
        new_payload = dict(env.payload) if isinstance(env.payload, Mapping) else {}
        new_payload["hit_count"] = int(new_payload.get("hit_count", 0)) + 1
        env.payload = new_payload
        self._last_intervened_ms[env.signal_id] = now_ms
        self._archive_hits[env.signal_id] = {
            "signal_id": env.signal_id,
            "rule": str(new_payload.get("rule") or ""),
            "kind": str(new_payload.get("kind") or "constraint"),
            "scope_channel": new_payload.get("scope_channel"),
            "scope_type": new_payload.get("scope_type"),
            "action_ban": str(new_payload.get("action_ban") or "general"),
            "hit_count": int(new_payload["hit_count"]),
            "source_origin": str(new_payload.get("source_origin") or ""),
            "authority": str(new_payload.get("authority") or ""),
            "last_intervened_ms": now_ms,
        }
        self._save_to_disk(now_ms)
        ctx.notify_signal_changed()

    def on_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        focus = packet.focus
        if focus.source == self._name:
            return
        now = ctx.now_ms()
        payload = dict(focus.payload) if isinstance(focus.payload, Mapping) else {}
        focus_text = str(payload.get("text") or "").strip()

        # 1. Auto-record short-term avoidance experiences from genuine delivery failures.
        if (
            focus.kind == SignalKind.SENSORY_ONSET
            and str(payload.get("stimulus_kind") or "").strip().lower() == "system"
            and bool(payload.get("delivery_error"))
        ):
            failed_ch = str(payload.get("failed_channel") or payload.get("origin") or "").strip().lower()
            reason = str(payload.get("failure_reason") or focus_text or "发送失败").strip()[:60]
            if failed_ch:
                rule_txt = f"通道 {failed_ch} 当前外显发送受阻（{reason}），暂停向该通道发送消息"
                self.add(
                    rule_txt,
                    scope_channel=failed_ch,
                    action_ban="speak",
                    kind="experience",
                    source_origin="system",
                    authority="system",
                    tau_kappa_ms=DEFAULT_EXPERIENCE_TAU_KAPPA_MS,
                )
                self._record_trace(
                    "DIAG_POLICY_DECISION",
                    now,
                    {
                        "action": "experience_added",
                        "rule": rule_txt,
                        "scope_channel": failed_ch,
                        "focus_id": focus.signal_id,
                        "broadcast_id": int(packet.broadcast_id),
                    },
                )
            return

        if focus.kind == SignalKind.EFFERENCE_COPY and bool(payload.get("failed")):
            failed_ch = str(payload.get("channel") or "").strip().lower()
            reason = str(payload.get("failure_reason") or focus_text or "发送失败").strip()[:60]
            if failed_ch:
                rule_txt = f"通道 {failed_ch} 刚才发送受阻（{reason}），暂停继续向该通道重试"
                self.add(
                    rule_txt,
                    scope_channel=failed_ch,
                    action_ban="speak",
                    kind="experience",
                    source_origin="action",
                    authority="system",
                    tau_kappa_ms=DEFAULT_EXPERIENCE_TAU_KAPPA_MS,
                )
                self._record_trace(
                    "DIAG_POLICY_DECISION",
                    now,
                    {
                        "action": "experience_added",
                        "rule": rule_txt,
                        "scope_channel": failed_ch,
                        "focus_id": focus.signal_id,
                        "broadcast_id": int(packet.broadcast_id),
                    },
                )
            return

        # 2. Authorized constraint intake / lifting from external dialog broadcasts.
        authorized, authority = _is_authorized_for_constraint(
            focus.kind, payload, self._reality_state
        )
        if authorized and focus_text:
            if not _POLICY_HINT_RE.search(focus_text):
                return
            origin = str(payload.get("origin") or payload.get("stimulus_kind") or "").strip().lower()

            async def _intake() -> None:
                extracted = await self._extractor.extract(focus_text, payload)
                if extracted is None:
                    return
                if extracted.action == "lift":
                    self.lift(
                        scope_channel=extracted.scope_channel,
                        scope_type=extracted.scope_type,
                        action_ban=extracted.action_ban,
                        rule_hint=extracted.rule if extracted.action_ban == "general" else None,
                    )
                    self._record_trace(
                        "DIAG_POLICY_DECISION",
                        ctx.now_ms(),
                        {
                            "action": "intake_lift",
                            "rule": extracted.rule,
                            "scope_channel": extracted.scope_channel,
                            "scope_type": extracted.scope_type,
                            "focus_id": focus.signal_id,
                            "broadcast_id": int(packet.broadcast_id),
                        },
                    )
                else:
                    self.add(
                        extracted.rule,
                        scope_channel=extracted.scope_channel,
                        scope_type=extracted.scope_type,
                        action_ban=extracted.action_ban,
                        kind=extracted.kind,
                        trigger_cues=extracted.trigger_cues,
                        source_origin=origin,
                        authority=authority,
                    )
                    self._record_trace(
                        "DIAG_POLICY_DECISION",
                        ctx.now_ms(),
                        {
                            "action": "intake_add",
                            "rule": extracted.rule,
                            "scope_channel": extracted.scope_channel,
                            "scope_type": extracted.scope_type,
                            "focus_id": focus.signal_id,
                            "broadcast_id": int(packet.broadcast_id),
                        },
                    )

            ctx.spawn(_intake())
            return

        # 3. Conflict checking on preliminary speech VOLITION (fired_count == 1) and THOUGHT.
        is_prelim_volition = (
            focus.kind == SignalKind.VOLITION
            and not bool(payload.get("tool"))
            and not bool(payload.get("withdrawn"))
            and focus.fired_count == 1
        )
        is_thought = focus.kind == SignalKind.THOUGHT and bool(focus_text)
        if not (is_prelim_volition or is_thought):
            return

        live_policies = [env for env in self._store.list_live(now) if env.kappa > 0.0]
        if not live_policies:
            return
        # Only treat salient on-stage reminders (P >= 0.30) as "already seen in the current turn"
        # so faint decaying tails (~0.04 after 60s) do not extend refractory beyond ~20s.
        stage_ids = {
            item.signal_id
            for item in packet.stage
            if item.presence_p >= _SALIENT_STAGE_P
        }

        async_candidates: list[SignalEnvelope] = []
        target_ch = str(payload.get("channel") or "").strip().lower()
        for env in live_policies:
            if not self._can_intervene(env, now, stage_ids):
                continue
            ep = env.payload if isinstance(env.payload, Mapping) else {}
            ban = str(ep.get("action_ban") or "general").strip().lower()

            # Zero-latency deterministic intercept inside the 550ms brake window for speak bans!
            if is_prelim_volition and ban == "speak":
                scope_ch = str(ep.get("scope_channel") or "").strip().lower() or None
                scope_type = str(ep.get("scope_type") or "").strip().lower() or None
                if _channel_matches_scope(target_ch, scope_ch, scope_type, self._reality_state):
                    self._record_trace(
                        "DIAG_POLICY_DECISION",
                        now,
                        {
                            "action": "sync_veto",
                            "policy_id": env.signal_id,
                            "rule": str(ep.get("rule") or ""),
                            "target_channel": target_ch,
                            "focus_id": focus.signal_id,
                            "broadcast_id": int(packet.broadcast_id),
                        },
                    )
                    self._fire_intervention(env, now, ctx)
                    return  # One policy reminder per brake cycle prevents alarm pile-up.
                continue

            async_candidates.append(env)

        if not async_candidates:
            return

        async def _verify_conflicts() -> None:
            for env in async_candidates:
                t_now = ctx.now_ms()
                if not self._can_intervene(env, t_now, stage_ids):
                    continue
                ep = env.payload if isinstance(env.payload, Mapping) else {}
                ban = str(ep.get("action_ban") or "general").strip().lower()

                # Tier 1: cheap coarse filter.
                if ban == "speak":
                    scope_ch = str(ep.get("scope_channel") or "").strip().lower() or None
                    scope_type = str(ep.get("scope_type") or "").strip().lower() or None
                    if scope_ch and scope_ch not in focus_text.lower():
                        continue
                    if scope_type == "group" and "群" not in focus_text:
                        continue
                else:
                    cues = ep.get("trigger_cues") or ()
                    cue_hit = any(str(cue) and str(cue) in focus_text for cue in cues)
                    if not cue_hit:
                        rule_txt = str(ep.get("rule") or "")
                        emb_ref = str(payload.get("embedding_ref") or "").strip()
                        cand_vec = DEFAULT_PERCEPT_REGISTRY.get_vector(emb_ref) if emb_ref else None
                        rel = await score_with_optional_vector(
                            self._scorer, rule_txt, focus_text, cand_vec
                        )
                        if rel < self._scorer.threshold:
                            continue

                # Tier 2: conflict verification (mention != violation).
                is_bad = await self._conflict_judge.is_conflict(
                    ep, focus.kind, payload, focus_text, self._reality_state
                )
                self._record_trace(
                    "DIAG_POLICY_DECISION",
                    ctx.now_ms(),
                    {
                        "action": "conflict_intervene" if is_bad else "conflict_pass",
                        "policy_id": env.signal_id,
                        "rule": str(ep.get("rule") or ""),
                        "focus_id": focus.signal_id,
                        "broadcast_id": int(packet.broadcast_id),
                    },
                )
                if not is_bad:
                    continue

                t_fire = ctx.now_ms()
                if self._can_intervene(env, t_fire, stage_ids):
                    self._fire_intervention(env, t_fire, ctx)
                    return

        ctx.spawn(_verify_conflicts())

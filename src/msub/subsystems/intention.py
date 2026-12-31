"""Episodic intention subsystem (minutes to hours scale, autonomous intake & progress echo)."""
from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

from msub.contracts.clock import RuntimeContext
from msub.contracts.media import DEFAULT_PERCEPT_REGISTRY, PerceptRegistry
from msub.contracts.signals import BroadcastPacket, SignalEnvelope, SignalKind
from msub.subsystems.base import BaseSubsystem
from msub.subsystems.resolution import (
    ClosureJudge,
    ExtractedIntention,
    IntentionExtractor,
    KeywordRelevanceScorer,
    RelevanceScorer,
    RuleClosureJudge,
    RuleIntentionExtractor,
    has_intention_hint,
    score_with_optional_vector,
)

_CUE_SPLIT_RE = re.compile(r"[\s、,，]+")
_PROGRESS_KINDS = frozenset({SignalKind.THOUGHT, SignalKind.VOLITION, SignalKind.EFFERENCE_COPY})
_CLOSURE_KINDS = frozenset({SignalKind.SENSORY_ONSET, SignalKind.VOLITION})
_LISTEN_KINDS = _PROGRESS_KINDS | _CLOSURE_KINDS
_INTAKE_KINDS = frozenset({SignalKind.SENSORY_ONSET, SignalKind.THOUGHT, SignalKind.VOLITION})
_LEADING_WRAP_RE = re.compile(r"^[（(][^）)]{1,24}[）)]\s*")


def _split_cue_keywords(cue: str | None) -> list[str]:
    if not cue:
        return []
    return [tok for tok in _CUE_SPLIT_RE.split(cue.strip()) if tok]


def _short_snippet(text: str, limit: int = 56) -> str:
    clean = _LEADING_WRAP_RE.sub("", str(text or "").strip())
    clean = re.sub(r"\s+", " ", clean).strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1] + "…"


def _format_progress_summary(
    focus_kind: SignalKind,
    focus_payload: Mapping[str, Any],
    focus_text: str,
) -> str:
    tool_name = str(focus_payload.get("tool") or "").strip()
    stim_kind = str(focus_payload.get("stimulus_kind") or "").strip().lower()
    if focus_kind == SignalKind.VOLITION and tool_name:
        arg = _short_snippet(focus_text, 32)
        return f"已调用工具 {tool_name}（{arg}）" if arg else f"已调用工具 {tool_name}"
    if focus_kind == SignalKind.SENSORY_ONSET and stim_kind == "tool":
        return f"已收到工具返回：{_short_snippet(focus_text, 48)}"
    if focus_kind == SignalKind.EFFERENCE_COPY:
        return _short_snippet(focus_text, 48)
    return _short_snippet(focus_text, 48)


class IntentionSubsystem(BaseSubsystem):
    """Maintains open short-to-medium horizon intentions with autonomous intake, progress echo, closure, and cue ignition."""

    def __init__(
        self,
        name: str = "intention",
        *,
        scorer: RelevanceScorer | None = None,
        judge: ClosureJudge | None = None,
        extractor: IntentionExtractor | None = None,
        percept_registry: PerceptRegistry = DEFAULT_PERCEPT_REGISTRY,
    ) -> None:
        super().__init__(name)
        self._scorer: RelevanceScorer = scorer if scorer is not None else KeywordRelevanceScorer()
        self._judge: ClosureJudge = judge if judge is not None else RuleClosureJudge()
        self._extractor: IntentionExtractor = extractor if extractor is not None else RuleIntentionExtractor()
        self._percept_registry = percept_registry
        self._progress_echoes: dict[str, str] = {}

    def add(
        self,
        text: str,
        *,
        kappa: float | None = None,
        u0: float | None = None,
        p0: float = 0.85,
        tau_p_ms: float = 30_000.0,
        tau_kappa_ms: float = 2 * 3_600_000.0,
        tau_r_ms: float = 60_000.0,
        cue: str | None = None,
    ) -> SignalEnvelope:
        goal = str(text).strip()
        keywords = _split_cue_keywords(cue)
        has_cue = bool(keywords)
        eff_kappa = (0.10 if has_cue else 0.45) if kappa is None else kappa
        eff_u0 = (0.10 if has_cue else 0.50) if u0 is None else u0
        payload: dict[str, Any] = {
            "text": goal,
            "goal": goal,
            "progress": "",
            "progress_steps": [],
            "cue": cue.strip() if isinstance(cue, str) and cue.strip() else None,
            "cue_keywords": keywords,
        }
        return self.emit(
            SignalKind.EPISODIC_INTENTION,
            payload,
            p0=p0,
            u0=eff_u0,
            tau_p_ms=tau_p_ms,
            tau_r_ms=tau_r_ms,
            kappa=eff_kappa,
            tau_kappa_ms=tau_kappa_ms,
            stage_onset_ms=None,
            last_fired_ms=None,
        )

    def _add_autonomous(self, extracted: ExtractedIntention, now_ms: int) -> SignalEnvelope:
        goal = extracted.goal.strip()
        keywords = _split_cue_keywords(extracted.cue)
        has_cue = bool(keywords)
        payload: dict[str, Any] = {
            "text": goal,
            "goal": goal,
            "progress": "",
            "progress_steps": [],
            "cue": extracted.cue.strip() if isinstance(extracted.cue, str) and extracted.cue.strip() else None,
            "cue_keywords": keywords,
            "autonomous": True,
        }
        return self.emit(
            SignalKind.EPISODIC_INTENTION,
            payload,
            p0=0.85,
            u0=0.10,
            tau_p_ms=30_000.0,
            tau_r_ms=60_000.0,
            kappa=0.15 if has_cue else 0.45,
            tau_kappa_ms=2 * 3_600_000.0,
            stage_onset_ms=None,
            onset_ms=now_ms,
            fired_count=1,
            last_fired_ms=now_ms,
        )

    def close(self, signal_id: str) -> bool:
        env = self._store.get(signal_id)
        if env is None:
            return False
        old_echo = self._progress_echoes.pop(signal_id, None)
        if old_echo is not None:
            self._store.remove(old_echo)
        if env.kappa == 0.0:
            return True
        env.kappa = 0.0
        self.ctx.notify_signal_changed()
        return True

    def _emit_progress_echo(
        self,
        parent: SignalEnvelope,
        *,
        anchor_signal_id: str | None,
        now_ms: int,
    ) -> None:
        old_echo = self._progress_echoes.pop(parent.signal_id, None)
        if old_echo is not None:
            self._store.remove(old_echo)
        eff_anchor = anchor_signal_id
        if not eff_anchor:
            _, stage_items = self.ctx.sample_stage()
            root_item = next((it for it in stage_items if it.anchor_id is None), None)
            if root_item is not None:
                eff_anchor = root_item.signal_id
        if not eff_anchor:
            return
        parent_payload = dict(parent.payload) if isinstance(parent.payload, Mapping) else {}
        echo_payload: dict[str, Any] = {
            "text": str(parent_payload.get("text") or ""),
            "goal": str(parent_payload.get("goal") or parent_payload.get("text") or ""),
            "progress": str(parent_payload.get("progress") or ""),
            "is_progress_echo": True,
            "parent_intention_id": parent.signal_id,
        }
        echo_env = self.emit(
            SignalKind.EPISODIC_INTENTION,
            echo_payload,
            p0=0.80,
            u0=0.0,
            tau_p_ms=30_000.0,
            tau_r_ms=1000.0,
            kappa=0.0,
            anchor_id=eff_anchor,
            onset_ms=now_ms,
            notify=False,
        )
        self._progress_echoes[parent.signal_id] = echo_env.signal_id

    def refresh(
        self,
        signal_id: str,
        *,
        progress: str | None = None,
        echo_to_stage: bool = False,
        anchor_signal_id: str | None = None,
    ) -> bool:
        env = self._store.get(signal_id)
        if env is None or env.kappa <= 0.0:
            return False
        now = self.ctx.now_ms()
        if progress:
            self._apply_progress(env, progress, now)
        else:
            env.onset_ms = now
            env.last_fired_ms = now
            env.fired_count = max(1, env.fired_count)
        if echo_to_stage:
            self._emit_progress_echo(env, anchor_signal_id=anchor_signal_id, now_ms=now)
        self.ctx.notify_signal_changed()
        return True

    @staticmethod
    def _apply_progress(
        env: SignalEnvelope,
        summary: str,
        now_ms: int,
    ) -> None:
        clean_sum = str(summary or "").strip()
        payload = dict(env.payload) if isinstance(env.payload, Mapping) else {}
        goal = str(payload.get("goal") or payload.get("text") or "").strip()
        if clean_sum:
            payload["goal"] = goal
            payload["progress"] = clean_sum
            steps = list(payload.get("progress_steps") or [])
            if not steps or steps[-1] != clean_sum:
                steps.append(clean_sum)
            payload["progress_steps"] = steps[-5:]
            payload["text"] = f"{goal}（进展：{clean_sum}）" if goal else clean_sum
            env.payload = payload
        env.onset_ms = now_ms
        env.last_fired_ms = now_ms
        env.fired_count = max(1, env.fired_count)

    @staticmethod
    def _normalize_goal(text: str) -> str:
        return re.sub(r"[\s，。！？、；：:,.!?;…（）()]+", "", str(text or "").lower())

    async def _is_duplicate_goal(self, goal: str, now_ms: int) -> bool:
        norm_cand = self._normalize_goal(goal)
        for env in self._store.list_live(now_ms):
            if env.kappa <= 0.0:
                continue
            payload = env.payload if isinstance(env.payload, Mapping) else {}
            existing = str(payload.get("goal") or payload.get("text") or "").strip()
            if not existing:
                continue
            norm_ex = self._normalize_goal(existing)
            if norm_cand and norm_ex:
                if norm_cand == norm_ex:
                    return True
                if min(len(norm_cand), len(norm_ex)) >= 4 and (norm_cand in norm_ex or norm_ex in norm_cand):
                    return True
            rel = await self._scorer.score(existing, goal)
            if rel >= max(0.55, self._scorer.threshold):
                return True
        return False

    def on_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        focus = packet.focus
        now = ctx.now_ms()
        focus_payload = dict(focus.payload) if isinstance(focus.payload, Mapping) else {}
        is_tool_request = bool(focus_payload.get("tool"))
        stim_kind = str(focus_payload.get("stimulus_kind") or "").strip().lower()
        is_tool_or_work_return = focus.kind == SignalKind.SENSORY_ONSET and stim_kind in ("tool", "work")

        # Skip preliminary unclosed speech volitions in readiness window.
        if (
            focus.kind == SignalKind.VOLITION
            and not is_tool_request
            and focus.is_unclosed
            and focus.fired_count < 2
        ):
            return

        cue_triggered_ids: set[str] = set()
        cue_changed = False

        # 1. Cue-triggered ignition on matching external sensory onset.
        if focus.kind == SignalKind.SENSORY_ONSET and not is_tool_or_work_return:
            focus_text = str(focus_payload.get("text", ""))
            for env in self._store.list_live(now):
                if env.kappa <= 0.0:
                    continue
                keywords = env.payload.get("cue_keywords") if isinstance(env.payload, dict) else None
                if not keywords:
                    continue
                if all(str(kw) in focus_text for kw in keywords):
                    env.last_fired_ms = None
                    env.onset_ms = now
                    env.u0 = 0.80
                    env.kappa = max(env.kappa, 0.45)
                    cue_triggered_ids.add(env.signal_id)
                    cue_changed = True
                    goal_txt = str((env.payload.get("goal") if isinstance(env.payload, Mapping) else "") or "")
                    self._record_trace(
                        "DIAG_INTENTION_DECISION",
                        now,
                        {
                            "action": "cue_triggered",
                            "signal_id": env.signal_id,
                            "goal": goal_txt,
                            "focus_id": focus.signal_id,
                            "broadcast_id": int(packet.broadcast_id),
                        },
                    )

        if cue_changed:
            ctx.notify_signal_changed()

        if focus.kind not in _LISTEN_KINDS or focus.source == self._name:
            return
        if bool(focus_payload.get("is_progress_echo")):
            return
        focus_text = str(focus_payload.get("text", "")).strip()
        emb_ref = str(focus_payload.get("embedding_ref") or "").strip()
        cand_vec = self._percept_registry.get_vector(emb_ref) if emb_ref else None
        if not focus_text and cand_vec is None:
            return

        candidates = [
            (
                env.signal_id,
                str(
                    (env.payload.get("goal") if isinstance(env.payload, Mapping) else None)
                    or (env.payload.get("text") if isinstance(env.payload, Mapping) else "")
                ).strip(),
            )
            for env in self._store.list_live(now)
            if env.kappa > 0.0 and env.signal_id not in cue_triggered_ids
        ]
        can_intake = (
            bool(focus_text)
            and focus.kind in _INTAKE_KINDS
            and not is_tool_request
            and not is_tool_or_work_return
            and not bool(focus_payload.get("withdrawn"))
            and has_intention_hint(focus_text)
        )
        if not candidates and not can_intake:
            return

        # 2. Autonomous intake, progress refresh (+ quiet stage echo), vector cue ignition, and closure.
        async def _evaluate_progress_closure_and_intake() -> None:
            changed = False
            matched_existing = False
            for sid, concern_text in candidates:
                if not concern_text:
                    continue
                env = self._store.get(sid)
                if env is None or env.kappa <= 0.0:
                    continue
                rel = await score_with_optional_vector(
                    self._scorer, concern_text, focus_text, cand_vec
                )
                if rel < self._scorer.threshold:
                    continue
                matched_existing = True

                # Cross-modal vector cue ignition for dormant/waiting off-stage intentions.
                if (
                    focus.kind == SignalKind.SENSORY_ONSET
                    and not is_tool_or_work_return
                    and cand_vec is not None
                    and env.last_fired_ms is not None
                    and rel >= max(0.50, self._scorer.threshold)
                ):
                    t_now = ctx.now_ms()
                    env.last_fired_ms = None
                    env.onset_ms = t_now
                    env.u0 = 0.80
                    env.kappa = max(env.kappa, 0.45)
                    changed = True
                    self._record_trace(
                        "DIAG_INTENTION_DECISION",
                        t_now,
                        {
                            "action": "vector_cue_triggered",
                            "signal_id": sid,
                            "goal": concern_text,
                            "relevance": round(float(rel), 4),
                            "focus_id": focus.signal_id,
                            "broadcast_id": int(packet.broadcast_id),
                        },
                    )
                    continue

                if (
                    focus.kind in _CLOSURE_KINDS
                    and not is_tool_request
                    and not is_tool_or_work_return
                ):
                    resolved = await self._judge.is_resolved(concern_text, focus_text, focus.kind)
                    self._record_trace(
                        "DIAG_INTENTION_DECISION",
                        ctx.now_ms(),
                        {
                            "action": "closure_resolved" if resolved else "closure_kept",
                            "signal_id": sid,
                            "goal": concern_text,
                            "relevance": round(float(rel), 4),
                            "focus_id": focus.signal_id,
                            "broadcast_id": int(packet.broadcast_id),
                        },
                    )
                    if resolved:
                        env = self._store.get(sid)
                        if env is not None and env.kappa > 0.0:
                            env.kappa = 0.0
                            old_echo = self._progress_echoes.pop(sid, None)
                            if old_echo is not None:
                                self._store.remove(old_echo)
                            changed = True
                        continue

                if focus.kind in _PROGRESS_KINDS or is_tool_or_work_return:
                    env = self._store.get(sid)
                    if env is not None and env.kappa > 0.0:
                        t_now = ctx.now_ms()
                        summary = _format_progress_summary(focus.kind, focus_payload, focus_text)
                        self._apply_progress(env, summary, t_now)
                        self._emit_progress_echo(env, anchor_signal_id=focus.signal_id, now_ms=t_now)
                        changed = True

            # Autonomous intake only on non-tool-return, non-withdrawn intake broadcasts.
            if not matched_existing and can_intake:
                extracted = await self._extractor.extract(focus_text, focus.kind, focus_payload)
                if extracted is not None and extracted.goal.strip():
                    t_now = ctx.now_ms()
                    if not await self._is_duplicate_goal(extracted.goal, t_now):
                        new_env = self._add_autonomous(extracted, t_now)
                        self._record_trace(
                            "DIAG_INTENTION_DECISION",
                            t_now,
                            {
                                "action": "autonomous_intake",
                                "signal_id": new_env.signal_id,
                                "goal": extracted.goal,
                                "cue": extracted.cue,
                                "focus_id": focus.signal_id,
                                "broadcast_id": int(packet.broadcast_id),
                            },
                        )
                        changed = False  # _add_autonomous already calls notify_signal_changed()

            if changed:
                ctx.notify_signal_changed()

        ctx.spawn(_evaluate_progress_closure_and_intake())

"""Private sliding working-memory buffer decoupled from P(t) and Stage Theta(t) (INV-1 / INV-2)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import re
from typing import Any

from msub.contracts.signals import BroadcastPacket, SignalKind

_PLACEHOLDER_TOKEN_RE = re.compile(
    r"\[(?:动画表情|图片|QQ表情|表情|语音消息|视频消息|卡片/转发消息|文件(?::[^\]]*)?)\]"
)
_QUOTE_PREFIX_RE = re.compile(r"^(?:\[引用「.*?」\]\s*)+")
_TRIM_PUNCT_RE = re.compile(r"[\s，。！？、；：:,.!?;…·\-—]+")
_LEADING_ENV_TAG_RE = re.compile(r"^[（(][^）)]{1,24}[）)]\s*")
_NUMBER_SEQ_RE = re.compile(r"\d+(?:\.\d+)?")
_SIG_STRIP_RE = re.compile(r"[\s，。！？、；：:,.!?;…·\-—（）()\[\]{}<>]+")


def _env_structural_signature(text: str) -> str:
    """Collapse coordinates/numbers and punctuation to detect consecutive ambient env churn."""
    s = _LEADING_ENV_TAG_RE.sub("", str(text or "").strip())
    s = _NUMBER_SEQ_RE.sub("#", s)
    s = _SIG_STRIP_RE.sub("", s).lower()
    return s


def is_low_info_placeholder(text: str, *, has_media: bool = False) -> bool:
    """Return True when text consists solely of media/sticker placeholders."""
    clean = _QUOTE_PREFIX_RE.sub("", str(text or "").strip()).strip()
    if not clean:
        return bool(has_media)
    tokens = _PLACEHOLDER_TOKEN_RE.findall(clean)
    if not tokens:
        return False
    remainder = _PLACEHOLDER_TOKEN_RE.sub("", clean)
    remainder = _TRIM_PUNCT_RE.sub("", remainder)
    return remainder == ""


def format_relative_age(age_ms: int) -> str:
    """Format non-negative millisecond age into a concise Chinese relative timestamp."""
    if age_ms < 5_000:
        return "刚刚"
    if age_ms < 60_000:
        return f"{max(1, age_ms // 1000)}秒前"
    if age_ms < 3_600_000:
        return f"{max(1, age_ms // 60_000)}分钟前"
    return f"{max(1, age_ms // 3_600_000)}小时前"


def _truncate(text: str, limit: int = 180) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1] + "…"


def _speaker_label(payload: Mapping[str, Any]) -> str:
    sender_name = str(payload.get("sender_name") or "").strip()
    sender_role = str(payload.get("sender_role") or "").strip().lower()
    if not sender_name and not sender_role:
        return ""
    if sender_role == "owner":
        return f"{sender_name}(主人)" if sender_name else "主人"
    if sender_role == "member":
        return f"{sender_name}(群成员)" if sender_name else "群成员"
    return sender_name


def _channel_display(channel_key: str, payload: Mapping[str, Any]) -> str:
    scope = str(payload.get("channel_scope") or "").strip().lower()
    platform = str(payload.get("platform") or "").strip().lower()
    if scope == "group":
        return f"QQ群({channel_key})" if platform == "qq" else f"群聊({channel_key})"
    if scope == "private":
        return f"私聊({channel_key})"
    if channel_key == "tool":
        return "工具"
    if channel_key == "system":
        return "系统"
    if channel_key == "dialog":
        return "对话"
    if channel_key == "env":
        return "环境"
    return channel_key


@dataclass
class WorkingMemoryItem:
    """Single compact entry stored in ReasoningSubsystem's private buffer."""

    seq: int
    timestamp_ms: int
    signal_id: str
    channel_key: str
    kind: SignalKind
    text: str
    speaker: str = ""
    channel_label: str = ""
    status: str = ""
    is_placeholder: bool = False
    folded_count: int = 1
    folded_ids: set[str] = field(default_factory=set)

    def format_line(self, now_ms: int) -> str:
        age = format_relative_age(max(0, now_ms - self.timestamp_ms))
        if self.kind == SignalKind.VOLITION:
            target = self.channel_key or "当前通道"
            if self.status == "withdrawn":
                prefix = f"话到嘴边已撤回，未发往 {target}"
            elif self.status == "pending":
                prefix = f"拟发往 {target}（待发）"
            elif self.status == "tool":
                prefix = f"调用工具 {target}"
            else:
                prefix = f"已提交发往 {target}"
            return f"[{age} · {prefix}] {self.text}".strip()

        if self.kind == SignalKind.THOUGHT:
            return f"[{age} · 挂念] {self.text}"

        if self.kind == SignalKind.POLICY_SIGNAL:
            return f"[{age} · 准则提醒] {self.text}"

        if self.kind == SignalKind.EFFERENCE_COPY:
            return f"[{age} · 发送受阻] {self.text}"

        if self.is_placeholder and self.folded_count > 1:
            ch = self.channel_label or self.channel_key or "外界"
            return f"[{age} · {ch}] 连续 {self.folded_count} 条动画表情/图片"

        if self.status == "env_folded" and self.folded_count > 1:
            ch = self.channel_label or self.channel_key or "环境"
            return f"[{age} · {ch}] 连续 {self.folded_count} 次环境动静（最新：{self.text}）"

        ch = self.channel_label or self.channel_key or "外界"
        if self.speaker:
            return f"[{age} · {ch} · {self.speaker}] {self.text}"
        return f"[{age} · {ch}] {self.text}"


class WorkingMemoryBuffer:
    """Time- and capacity-bounded rolling memory with placeholder folding and per-channel quota.

    Pure internal buffer: emits zero envelopes, contributes zero P(t), and never raises Theta(t).
    All timestamps are supplied explicitly from RuntimeContext.now_ms() (INV-2).
    """

    def __init__(
        self,
        *,
        window_ms: int = 10 * 60_000,
        max_items: int = 24,
        per_channel_min: int = 4,
    ) -> None:
        self._window_ms = max(1, int(window_ms))
        self._max_items = max(1, int(max_items))
        self._per_channel_min = max(0, int(per_channel_min))
        self._seq: int = 0
        self._items: list[WorkingMemoryItem] = []

    def clear(self) -> None:
        self._items.clear()

    def items(self, now_ms: int) -> list[WorkingMemoryItem]:
        self._prune(now_ms)
        return list(self._items)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _find_by_signal_id(self, signal_id: str) -> WorkingMemoryItem | None:
        for item in reversed(self._items):
            if item.signal_id == signal_id:
                return item
        return None

    def _last_on_channel(self, channel_key: str) -> WorkingMemoryItem | None:
        for item in reversed(self._items):
            if item.channel_key == channel_key:
                return item
        return None

    def record_broadcast(self, packet: BroadcastPacket, now_ms: int) -> None:
        focus = packet.focus
        payload = focus.payload if isinstance(focus.payload, Mapping) else {}
        text = str(payload.get("text", "")).strip()
        if not text and not bool(payload.get("tool")):
            return

        if focus.kind == SignalKind.SENSORY_ONSET:
            stim_kind = str(payload.get("stimulus_kind") or "other").strip().lower()
            if stim_kind == "tool":
                ch_key = "tool"
                ch_label = "工具返回"
                speaker = ""
                is_ph = False
            elif stim_kind in ("system", "work"):
                ch_key = str(
                    payload.get("failed_channel")
                    or payload.get("origin")
                    or stim_kind
                ).strip().lower()
                ch_label = "系统反馈" if stim_kind == "system" else "工作区"
                speaker = ""
                is_ph = False
            else:
                ch_key = str(payload.get("origin") or stim_kind).strip().lower()
                ch_label = _channel_display(ch_key, payload)
                speaker = _speaker_label(payload)
                is_ph = is_low_info_placeholder(text, has_media=bool(payload.get("has_media")))

            existing = self._find_by_signal_id(focus.signal_id)
            if existing is not None:
                existing.timestamp_ms = now_ms
                existing.text = _truncate(text, 180)
                self._prune(now_ms)
                return

            if is_ph:
                prev_ch = self._last_on_channel(ch_key)
                if prev_ch is not None and prev_ch.kind == SignalKind.SENSORY_ONSET and prev_ch.is_placeholder:
                    prev_ch.folded_count += 1
                    prev_ch.timestamp_ms = now_ms
                    prev_ch.signal_id = focus.signal_id
                    prev_ch.folded_ids.add(focus.signal_id)
                    prev_ch.text = _truncate(text, 80)
                    prev_ch.speaker = ""
                    self._prune(now_ms)
                    return

            if stim_kind == "env" and not speaker:
                prev_ch = self._last_on_channel(ch_key)
                if (
                    prev_ch is not None
                    and prev_ch.kind == SignalKind.SENSORY_ONSET
                    and not prev_ch.is_placeholder
                    and not prev_ch.speaker
                ):
                    cur_sig = _env_structural_signature(text)
                    prev_sig = _env_structural_signature(prev_ch.text)
                    same_text = _truncate(text, 180) == prev_ch.text
                    same_struct = len(cur_sig) >= 4 and cur_sig == prev_sig
                    if same_text or same_struct:
                        prev_ch.folded_count += 1
                        prev_ch.timestamp_ms = now_ms
                        prev_ch.signal_id = focus.signal_id
                        prev_ch.folded_ids.add(focus.signal_id)
                        prev_ch.text = _truncate(text, 120)
                        prev_ch.status = "env_folded"
                        self._prune(now_ms)
                        return

            item = WorkingMemoryItem(
                seq=self._next_seq(),
                timestamp_ms=now_ms,
                signal_id=focus.signal_id,
                channel_key=ch_key,
                kind=focus.kind,
                text=_truncate(text, 180),
                speaker=speaker,
                channel_label=ch_label,
                is_placeholder=is_ph,
                folded_count=1,
                folded_ids={focus.signal_id},
            )
            self._items.append(item)
            self._prune(now_ms)
            return

        if focus.kind == SignalKind.VOLITION:
            tool = str(payload.get("tool") or "").strip().lower()
            target_ch = str(payload.get("channel") or "").strip().lower()
            if tool:
                status = "tool"
                ch_key = tool
            elif bool(payload.get("withdrawn")):
                status = "withdrawn"
                ch_key = target_ch
            elif focus.is_unclosed and focus.fired_count < 2:
                status = "pending"
                ch_key = target_ch
            else:
                status = "committed"
                ch_key = target_ch

            existing = self._find_by_signal_id(focus.signal_id)
            if existing is not None:
                existing.timestamp_ms = now_ms
                existing.status = status
                existing.text = _truncate(text, 180)
                existing.channel_key = ch_key or existing.channel_key
                self._prune(now_ms)
                return

            self._items.append(
                WorkingMemoryItem(
                    seq=self._next_seq(),
                    timestamp_ms=now_ms,
                    signal_id=focus.signal_id,
                    channel_key=ch_key,
                    kind=focus.kind,
                    text=_truncate(text, 180),
                    status=status,
                    folded_ids={focus.signal_id},
                )
            )
            self._prune(now_ms)
            return

        if focus.kind == SignalKind.THOUGHT:
            # Keep only unresolved/open thoughts so closed internal chatter never floods the window
            # and evaporated closed thoughts stay out of context once P(t) <= P_MIN.
            if not (focus.is_unclosed or bool(payload.get("open"))):
                return
            existing = self._find_by_signal_id(focus.signal_id)
            if existing is not None:
                existing.timestamp_ms = now_ms
                existing.text = _truncate(text, 140)
            else:
                self._items.append(
                    WorkingMemoryItem(
                        seq=self._next_seq(),
                        timestamp_ms=now_ms,
                        signal_id=focus.signal_id,
                        channel_key="internal",
                        kind=focus.kind,
                        text=_truncate(text, 140),
                        folded_ids={focus.signal_id},
                    )
                )
            self._prune(now_ms)
            return

        if focus.kind == SignalKind.POLICY_SIGNAL:
            existing = self._find_by_signal_id(focus.signal_id)
            if existing is not None:
                existing.timestamp_ms = now_ms
                existing.text = _truncate(text, 140)
            else:
                self._items.append(
                    WorkingMemoryItem(
                        seq=self._next_seq(),
                        timestamp_ms=now_ms,
                        signal_id=focus.signal_id,
                        channel_key="policy",
                        kind=focus.kind,
                        text=_truncate(text, 140),
                        folded_ids={focus.signal_id},
                    )
                )
            self._prune(now_ms)
            return

        if focus.kind == SignalKind.EFFERENCE_COPY and bool(payload.get("failed")):
            ch_key = str(payload.get("channel") or "output").strip().lower()
            existing = self._find_by_signal_id(focus.signal_id)
            if existing is None:
                self._items.append(
                    WorkingMemoryItem(
                        seq=self._next_seq(),
                        timestamp_ms=now_ms,
                        signal_id=focus.signal_id,
                        channel_key=ch_key,
                        kind=focus.kind,
                        text=_truncate(text, 140),
                        folded_ids={focus.signal_id},
                    )
                )
                self._prune(now_ms)

    def mark_volition_withdrawn(self, signal_id: str, now_ms: int) -> None:
        item = self._find_by_signal_id(signal_id)
        if item is not None and item.kind == SignalKind.VOLITION:
            item.status = "withdrawn"
            item.timestamp_ms = now_ms

    def _prune(self, now_ms: int) -> None:
        cutoff = now_ms - self._window_ms
        self._items = [item for item in self._items if item.timestamp_ms >= cutoff]
        if len(self._items) <= self._max_items:
            return

        # Group by channel_key ordered newest-first per channel.
        by_channel: dict[str, list[WorkingMemoryItem]] = {}
        for item in self._items:
            by_channel.setdefault(item.channel_key, []).append(item)

        # Sort channels by their most recent item recency so active channels get quota priority.
        channel_order = sorted(
            by_channel.keys(),
            key=lambda ch: (by_channel[ch][-1].timestamp_ms, by_channel[ch][-1].seq),
            reverse=True,
        )

        kept_seqs: set[int] = set()
        if self._per_channel_min > 0:
            # Round-robin reserve up to per_channel_min per channel so no noisy channel starves another.
            for depth in range(1, self._per_channel_min + 1):
                if len(kept_seqs) >= self._max_items:
                    break
                for ch in channel_order:
                    if len(kept_seqs) >= self._max_items:
                        break
                    bucket = by_channel[ch]
                    if len(bucket) >= depth:
                        cand = bucket[-depth]
                        if cand.seq not in kept_seqs:
                            kept_seqs.add(cand.seq)

        # Fill remaining slots globally by recency.
        if len(kept_seqs) < self._max_items:
            for item in sorted(self._items, key=lambda it: (it.timestamp_ms, it.seq), reverse=True):
                if len(kept_seqs) >= self._max_items:
                    break
                if item.seq not in kept_seqs:
                    kept_seqs.add(item.seq)

        self._items = [item for item in self._items if item.seq in kept_seqs]

    def render_lines(
        self,
        now_ms: int,
        exclude_signal_ids: set[str] | frozenset[str] = frozenset(),
    ) -> list[str]:
        self._prune(now_ms)
        lines: list[str] = []
        for item in self._items:
            if exclude_signal_ids:
                if item.folded_count > 1:
                    if item.folded_ids and item.folded_ids.issubset(exclude_signal_ids):
                        continue
                elif item.signal_id in exclude_signal_ids:
                    continue
            lines.append(item.format_line(now_ms))
        return lines

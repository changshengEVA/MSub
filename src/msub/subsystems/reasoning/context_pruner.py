"""Context pruner enforcing P(t) > P_MIN visibility window alignment (INV-4 / §4.7)."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from msub.contracts.media import DEFAULT_PERCEPT_REGISTRY, PerceptRegistry
from msub.contracts.signals import BroadcastPacket, SignalEnvelope, SignalKind, StageItemSnapshot
from msub.core.dynamics import P_MIN
from msub.subsystems.reasoning.working_memory import WorkingMemoryBuffer

_KIND_LABELS: dict[SignalKind, str] = {
    SignalKind.SENSORY_ONSET: "感官余音",
    SignalKind.MEMORY_ECHO: "记忆回声",
    SignalKind.EFFERENCE_COPY: "动作副本",
    SignalKind.THOUGHT: "内部默念",
    SignalKind.VOLITION: "外显意向",
    SignalKind.EPISODIC_INTENTION: "在途意图",
    SignalKind.LONG_TERM_DRIVE: "心底关切",
    SignalKind.POLICY_SIGNAL: "准则/经验提醒",
    SignalKind.CUSTOM: "其他信号",
}

SYSTEM_PROMPT = (
    "你是位于意识舞台内部的推理流模块（不是顶层调度器，也不是意识本身）。"
    "请仅使用 <thought>...</thought> 和 <volition>...</volition> 标签输出简短念头："
    "\n- <thought> 表示内部默念，不会触发外部动作；每次 <thought> 尽量简短聚焦（1～2 句、只推进一小步思考），"
    "不必把整段推理憋在一个超长标签里，便于内部联想与行为准则随时介入；"
    "\n- <volition> 表示外显言行意向，不带 tool 属性时会被动作子系统说出口；"
    "\n- <volition tool=\"clock\">now</volition> 查看当前日期、星期、具体时间与时区（也可填 UTC、UTC+9、Asia/Tokyo 等时区）；"
    "\n- <volition tool=\"gmail_recent\">条数或 unread</volition> 读取近30天最多20封最新邮件摘要；"
    "\n- <volition tool=\"gmail_search\">关键词或 Gmail 查询语法</volition> 搜索最多20封邮件摘要；"
    "\n- <volition tool=\"gmail_read\">邮件id或关键词</volition> 查看具体某封邮件全文与附件信息；"
    "\n- <volition tool=\"gmail_thread\">id或关键词</volition> 查看同一邮件串往来上下文；"
    "\n- <volition tool=\"gmail_draft\">reply_to: 邮件id\n回复正文（或 to: 邮箱\nsubject: 主题\n\n正文）</volition> 创建邮件或回信草稿存入草稿箱（写信/回信默认优先存草稿并告知主人确认）；"
    "\n- <volition tool=\"gmail_send\">draft_id: 草稿id（或 to/subject/正文）</volition> 直接发送邮件（仅在已开启发送权限且主人明确要求直接发出时使用）；"
    "\n- <volition tool=\"web_search\">搜索关键词</volition> 联网搜索实时信息、新闻或未知资料摘要；"
    "\n- <volition tool=\"web_fetch\">https://网页链接</volition> 抓取并精读指定网页正文纯文本；"
    "\n- <volition tool=\"calendar_upcoming\">today / tomorrow / 7d / todos 或关键词</volition> 查看近期日程安排与待办事项；"
    "\n- <volition tool=\"calendar_add\">时间 | 事项 | 地点（如 \"明天 15:00 | 项目评审 | A座\" 或 \"todo | 提交周报\"）</volition> 新增日程或待办；"
    "\n- <volition tool=\"calendar_done\">cal:编号 或事项关键词</volition> 将已完成或取消的日程/待办标记结项；"
    "\n- <volition tool=\"weather\">城市名（如 \"成都\"）</volition> 查询实时天气、未来温差与降雨/骤降温预警；"
    "\n- 发出带 tool 属性的 <volition tool=\"...\"> 后请结束本轮输出，等工具返回广播上台后再据实回应；"
    "\n- 只输出 <thought> 而不输出 <volition>（保持沉默）是完全合法的；"
    "\n- 面对非对话的环境感知（如画面局部变化、背景动静等 env 信号）且无人向你搭话、亦无紧急异常或未完结待办线索时，"
    "默认保持外显沉默（仅输出简短 <thought> 观察或不发 <volition>），切勿没话找话；"
    "\n- 若提出尚未解决的问题、悬念，或正在努力回想某件过往细节，可加属性 open=\"1\"（如 <thought open=\"1\">具体疑问或回想线索</thought>），"
    "这将保持挂念张力并在需要时自然触发深层记忆回想；"
    "\n- 切勿假装看见未挂载感官（如图片、动画表情、语音）的实际画面或声音内容；"
    "\n- 回答务必简洁自然，紧贴当前焦点、在场快照与近期工作记忆流水，不要编造窗口之外的记忆。"
)


def _normalize_channels(channels: Mapping[str, str] | None) -> dict[str, str]:
    if not channels:
        return {}
    out: dict[str, str] = {}
    for key, desc in channels.items():
        clean_key = str(key or "").strip().lower()
        if clean_key:
            out[clean_key] = str(desc or "").strip()
    return out


_MODALITY_NAMES: dict[str, str] = {
    "text": "文本",
    "vision": "视觉",
    "audio": "听觉",
}


def _format_reality_base(
    reality_state: Mapping[str, Any] | None,
    norm_channels: dict[str, str],
) -> str:
    rs = reality_state if isinstance(reality_state, Mapping) else {}
    raw_mods = rs.get("modalities")
    mods = [
        str(m).strip().lower()
        for m in raw_mods
        if str(m or "").strip()
    ] if isinstance(raw_mods, (list, tuple)) else []
    mod_set = set(mods)

    lines: list[str] = []
    if mod_set:
        mounted = "、".join(_MODALITY_NAMES.get(m, m) for m in ("text", "vision", "audio") if m in mod_set)
        missing = [
            name for key, name in (("vision", "视觉"), ("audio", "听觉"))
            if key not in mod_set
        ]
        if missing:
            missing_str = "/".join(missing)
            lines.append(
                f"- 感官模态边界：当前仅挂载{mounted}感官，未挂载{missing_str}感官，"
                f"无法查看图片、动画表情、视频或语音的实际内容（遇到占位符请如实说明或忽略）。"
            )
        else:
            lines.append(f"- 感官模态边界：当前已挂载{mounted}感官。")
        if "vision" in mod_set:
            lines.append(
                "- 视觉双分辨率与主动注视：全局视野为低清余光概览（细节或小字可能模糊），"
                "仅当前视线中心 gaze=(x, y) 处提供 1:1 高清中央凹切片；"
                "若需看清某处模糊细节，先输出 <thought open=\"1\">待确认的视觉悬念</thought>，"
                "紧接着输出 <volition tool=\"gaze\">x, y</volition>"
                "（x, y 为 0.0~1.0 归一化坐标，左上 0,0 右下 1,1）移动视线定睛细看。"
            )
    elif norm_channels:
        lines.append("- 感官模态边界：仅以各在线外壳实际输入的模态为准，勿假装感知未提供的内容。")

    raw_sensors = rs.get("sensors")
    if isinstance(raw_sensors, Mapping) and raw_sensors:
        sensor_items: list[str] = []
        for sid, desc in sorted(raw_sensors.items()):
            clean_sid = str(sid or "").strip()
            clean_desc = str(desc or "").strip()
            if clean_sid:
                sensor_items.append(f"{clean_sid}（{clean_desc}）" if clean_desc else clean_sid)
        if sensor_items:
            lines.append(
                f"- 在线环境感知源：{'、'.join(sensor_items)}（仅单向输入环境/事件感知，非外显说话通道）"
            )

    identities = rs.get("identities")
    if isinstance(identities, (list, tuple)):
        for ident in identities:
            if not isinstance(ident, Mapping):
                continue
            plat = str(ident.get("platform") or "").strip().upper() or "外壳"
            nick = str(ident.get("nickname") or "").strip()
            sid = str(ident.get("self_id") or "").strip()
            if nick or sid:
                label = f"{nick}（账号 {sid}）" if (nick and sid) else (nick or f"账号 {sid}")
                lines.append(f"- 自身标识（{plat}）：{label}")

    if not lines:
        return ""
    return "【客观现实与感官底座】\n" + "\n".join(lines)


def build_system_prompt(
    persona: str | None = None,
    *,
    available_channels: Mapping[str, str] | None = None,
    reality_state: Mapping[str, Any] | None = None,
) -> str:
    """Build two-layer system prompt: objective reality/channels + malleable persona."""
    prompt = SYSTEM_PROMPT
    norm_channels = _normalize_channels(available_channels)
    rs = reality_state if isinstance(reality_state, Mapping) else {}
    ch_meta = rs.get("channel_meta") if isinstance(rs.get("channel_meta"), Mapping) else {}

    reality_block = _format_reality_base(rs, norm_channels)
    if reality_block:
        prompt = f"{prompt}\n\n{reality_block}"

    if norm_channels:
        lines: list[str] = []
        for ch, desc in sorted(norm_channels.items()):
            meta = ch_meta.get(ch) if isinstance(ch_meta.get(ch), Mapping) else {}
            scope = str(meta.get("scope") or "").strip().lower()
            topology = str(meta.get("topology") or "").strip()
            if not topology:
                if scope == "private":
                    topology = "1对1专属私聊"
                elif scope == "group":
                    topology = "多人公开群聊"
            base_line = f"- {ch}: {desc}" if desc else f"- {ch}"
            if topology:
                base_line = f"{base_line} [{topology}]"
            lines.append(base_line)

        prompt = (
            f"{prompt}\n\n"
            "【当前在线外显通道】\n"
            + "\n".join(lines)
            + "\n"
            "对外向外部通道说话时，请在 `<volition channel=\"通道ID\">...</volition>` 中自主选择目标通道"
            "（可选附加 `emotion=\"...\"` 表达情绪语气）；既可回应刺激来源通道，也可跨通道传话，"
            "或在内部意图/长期关切触发且你想主动联系对方时向指定在线通道发消息；"
            "发往公开群聊前请留意该通道对全员可见，切勿混淆私聊与群聊对象；"
            "若仅内部思考不对外开口，只输出 `<thought>...</thought>` 即可"
            "（注意：调用工具 `<volition tool=\"...\">` 时无需填写 `channel`）。"
        )
    clean = str(persona or "").strip()
    if clean:
        prompt = (
            f"{prompt}\n\n"
            "【主体人格与表达底色】（可塑自我概念，仅影响你的性格视角与说话语气，不改变上述客观感官与通道边界；"
            "仍须严格使用 <thought>/<volition> 标签，且不要编造未在场事实）：\n"
            f"{clean}"
        )
    return prompt


@dataclass(frozen=True)
class GenerationRequest:
    """Immutable prompt package passed to a ReasoningBackend."""

    messages: list[dict[str, str]]
    focus: StageItemSnapshot
    stage: tuple[StageItemSnapshot, ...]
    recent_texts: tuple[str, ...]
    interrupted_prefix: str | None
    sleep: Callable[[int], Awaitable[None]]
    images: tuple[dict[str, Any], ...] = ()


def _own_trace(env: SignalEnvelope, now_ms: int) -> float:
    dt = now_ms - env.onset_ms
    if dt <= 0:
        return env.p0
    if env.tau_p_ms <= 0:
        return 0.0
    return env.p0 * math.exp(-dt / env.tau_p_ms)


def _kind_label(kind: SignalKind) -> str:
    return _KIND_LABELS.get(kind, kind.value)


def _stage_item_label(item: StageItemSnapshot) -> str:
    base = _kind_label(item.kind)
    payload = item.payload if isinstance(item.payload, Mapping) else {}
    if item.kind == SignalKind.SENSORY_ONSET:
        modality = str(payload.get("modality") or "").strip().lower()
        if modality == "vision":
            base = "视觉感官"
            gaze_xy = payload.get("gaze_xy")
            if isinstance(gaze_xy, (list, tuple)) and len(gaze_xy) == 2:
                try:
                    base = f"{base} · 视线({float(gaze_xy[0]):.2f},{float(gaze_xy[1]):.2f})"
                except (TypeError, ValueError):
                    pass
        elif modality == "audio":
            base = "听觉感官"
    origin = str(payload.get("origin") or "").strip()
    sender_name = str(payload.get("sender_name") or "").strip()
    sender_role = str(payload.get("sender_role") or "").strip().lower()
    channel_scope = str(payload.get("channel_scope") or "").strip().lower()
    platform = str(payload.get("platform") or "").strip().lower()
    mentioned_self = bool(payload.get("mentioned_self"))

    if sender_name or sender_role or channel_scope:
        if channel_scope == "group" and origin:
            ch_str = f"QQ群({origin})" if platform == "qq" else f"群聊({origin})"
        elif channel_scope == "private" and origin:
            ch_str = f"私聊({origin})"
        elif channel_scope == "mail" or platform == "gmail":
            ch_str = f"邮箱({origin})" if origin else "邮箱"
        else:
            ch_str = origin
        parts = [base]
        if ch_str:
            parts.append(f"来自 {ch_str}")
        if sender_role == "owner":
            speaker_str = f"{sender_name}(主人)" if sender_name else "主人"
        elif sender_role == "member":
            speaker_str = f"{sender_name}(群成员)" if sender_name else "群成员"
        elif sender_role == "external_mail":
            speaker_str = f"{sender_name}(外部来信)" if sender_name else "外部来信"
        elif sender_role == "vip_mail":
            speaker_str = f"{sender_name}(重要联系人来信)" if sender_name else "重要联系人来信"
        else:
            speaker_str = sender_name
        if speaker_str:
            mention_suffix = " @了你" if mentioned_self else ""
            parts.append(f"发言者: {speaker_str}{mention_suffix}")
        elif mentioned_self:
            parts.append("@了你")
        return " · ".join(parts)

    if origin:
        return f"{base} · 来自 {origin}"
    return base


def _format_stage_item(item: StageItemSnapshot) -> str:
    text = str(item.payload.get("text", "")).strip()
    flag = " [未决]" if item.is_unclosed else ""
    return f"- [{_stage_item_label(item)} | P={item.presence_p:.2f}]{flag} {text}"


class ContextPruner:
    """Builds LLM input messages strictly filtered by live presence P(t) > P_MIN."""

    def __init__(
        self,
        p_min: float = P_MIN,
        own_source: str = "reasoning",
        *,
        persona: str | None = None,
        available_channels: Mapping[str, str] | None = None,
        reality_state: Mapping[str, Any] | None = None,
        percept_registry: PerceptRegistry = DEFAULT_PERCEPT_REGISTRY,
        max_companion_items: int = 6,
    ) -> None:
        self._p_min = float(p_min)
        self._own_source = own_source
        self._persona: str = str(persona or "").strip()
        self._available_channels: dict[str, str] = _normalize_channels(available_channels)
        self._reality_state: dict[str, Any] = dict(reality_state) if isinstance(reality_state, Mapping) else {}
        self._percept_registry = percept_registry
        self._max_companion_items = max(0, int(max_companion_items))

    @property
    def persona(self) -> str:
        return self._persona

    def set_persona(self, persona: str | None) -> None:
        self._persona = str(persona or "").strip()

    @property
    def available_channels(self) -> dict[str, str]:
        return dict(self._available_channels)

    def set_available_channels(self, channels: Mapping[str, str] | None) -> None:
        self._available_channels = _normalize_channels(channels)

    @property
    def reality_state(self) -> dict[str, Any]:
        return dict(self._reality_state)

    def set_reality_state(self, state: Mapping[str, Any] | None) -> None:
        self._reality_state = dict(state) if isinstance(state, Mapping) else {}

    def build(
        self,
        own_envelopes: Sequence[SignalEnvelope],
        packet: BroadcastPacket,
        now_ms: int,
        *,
        sleep: Callable[[int], Awaitable[None]],
        interrupted_prefix: str | None = None,
        working_memory: WorkingMemoryBuffer | None = None,
        just_withdrawn: Sequence[SignalEnvelope] | None = None,
    ) -> GenerationRequest:
        failed_focus_ids: set[str] = set()
        for item in packet.stage:
            if item.kind == SignalKind.EFFERENCE_COPY and bool(item.payload.get("failed")):
                fid = str(item.payload.get("focus_id") or "").strip()
                if fid:
                    failed_focus_ids.add(fid)

        recent_items: list[tuple[int, str, str]] = []
        recent_own_ids: set[str] = set()
        for env in own_envelopes:
            if _own_trace(env, now_ms) <= self._p_min:
                continue
            payload = env.payload if isinstance(env.payload, dict) else {}
            txt = str(payload.get("text", "")).strip()
            tool = str(payload.get("tool") or "").strip()
            target_ch = str(payload.get("channel") or "").strip()
            if tool:
                label = f"[已调用工具 {tool}] {txt}".strip()
                recent_items.append((env.onset_ms, env.signal_id, label))
                recent_own_ids.add(env.signal_id)
            elif env.kind == SignalKind.VOLITION and target_ch:
                if bool(payload.get("withdrawn")):
                    label = f"[话到嘴边已撤回，未发往 {target_ch}] {txt}".strip()
                elif env.kappa > 0.0 and env.fired_count < 2:
                    label = f"[拟发往 {target_ch}（待发）] {txt}".strip()
                elif env.signal_id in failed_focus_ids:
                    label = f"[发往 {target_ch} 受阻未送达] {txt}".strip()
                else:
                    label = f"[已提交发往 {target_ch}] {txt}".strip()
                recent_items.append((env.onset_ms, env.signal_id, label))
                recent_own_ids.add(env.signal_id)
            elif env.kind == SignalKind.VOLITION and bool(payload.get("withdrawn")):
                label = f"[话到嘴边已撤回，未发出] {txt}".strip()
                recent_items.append((env.onset_ms, env.signal_id, label))
                recent_own_ids.add(env.signal_id)
            elif env.kind == SignalKind.VOLITION and env.signal_id in failed_focus_ids:
                label = f"[外显发送受阻未送达] {txt}".strip()
                recent_items.append((env.onset_ms, env.signal_id, label))
                recent_own_ids.add(env.signal_id)
            elif txt:
                recent_items.append((env.onset_ms, env.signal_id, txt))
                recent_own_ids.add(env.signal_id)
        recent_items.sort(key=lambda row: (row[0], row[1]))
        recent_texts = tuple(row[2] for row in recent_items)

        other_external = [
            item
            for item in packet.stage
            if item.source != self._own_source and item.signal_id != packet.focus.signal_id
        ]
        root_items = [item for item in other_external if item.anchor_id is None]
        companion_items = sorted(
            (item for item in other_external if item.anchor_id is not None),
            key=lambda it: (-it.presence_p, -it.onset_ms, it.signal_id),
        )[: self._max_companion_items]
        visible_other = sorted(
            (*root_items, *companion_items),
            key=lambda it: (-it.presence_p, it.signal_id),
        )
        stage_lines = [_format_stage_item(item) for item in visible_other]
        focus_text = str(packet.focus.payload.get("text", "")).strip()
        if packet.focus.kind == SignalKind.MEMORY_ECHO:
            focus_block = (
                f"刚浮现的内部记忆回想 [{_stage_item_label(packet.focus)}]"
                f"（U={packet.focus_urgency_u:.2f}, Θ={packet.threshold_theta:.2f}，属内部联想回声而非外部新指令）：\n"
                f"{focus_text}\n"
                "（提示：请结合在场未决思考判断是否需要采纳；若无待办或无需开口，仅输出 <thought> 保持外显沉默。）"
            )
        else:
            focus_block = (
                f"当前焦点 [{_stage_item_label(packet.focus)}]"
                f"（U={packet.focus_urgency_u:.2f}, Θ={packet.threshold_theta:.2f}）：\n{focus_text}"
            )

        exclude_ids: set[str] = {packet.focus.signal_id}
        exclude_ids.update(item.signal_id for item in packet.stage)
        exclude_ids.update(recent_own_ids)

        sections: list[str] = []
        if working_memory is not None:
            wm_lines = working_memory.render_lines(now_ms, exclude_ids)
            if wm_lines:
                sections.append("近期工作记忆流水：\n" + "\n".join(f"- {line}" for line in wm_lines))
        if recent_texts:
            sections.append("仍在场内的近期念头：\n" + "\n".join(f"- {t}" for t in recent_texts))
        if stage_lines:
            sections.append("舞台其它在场信号：\n" + "\n".join(stage_lines))
        if just_withdrawn:
            wd_lines = []
            for env in just_withdrawn:
                p = env.payload if isinstance(env.payload, dict) else {}
                ch = str(p.get("channel") or "").strip()
                t = str(p.get("text") or "").strip()
                wd_lines.append(f"- 原拟发往 {ch or '当前通道'}：{t}" if t else f"- 原拟发往 {ch or '当前通道'}")
            sections.append(
                "（刹车提示）刚才准备发出的外显消息已在出口前撤回，对方并未收到：\n"
                + "\n".join(wd_lines)
                + "\n请结合当前新焦点决定是保持沉默、咽回不发，还是重新组织回应。"
            )
        sections.append(focus_block)

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": build_system_prompt(
                    self._persona,
                    available_channels=self._available_channels,
                    reality_state=self._reality_state or None,
                ),
            },
            {"role": "user", "content": "\n\n".join(sections)},
        ]

        if interrupted_prefix:
            messages.append({"role": "assistant", "content": interrupted_prefix})
            messages.append(
                {
                    "role": "user",
                    "content": f"（新广播插入）焦点：{focus_text}，请从中断处自然续写。",
                }
            )

        images: list[dict[str, Any]] = []
        seen_media_ids: set[str] = set()
        seen_overview = False
        other_stage = sorted(
            (it for it in packet.stage if it.signal_id != packet.focus.signal_id),
            key=lambda it: (-it.onset_ms, -it.presence_p, it.signal_id),
        )
        ordered_items = [packet.focus, *other_stage]
        for item in ordered_items:
            if len(images) >= 4:
                break
            p_map = item.payload if isinstance(item.payload, Mapping) else {}
            for ref_key in ("media_ref", "fovea_ref"):
                if len(images) >= 4:
                    break
                mid = str(p_map.get(ref_key) or "").strip()
                if not mid or mid in seen_media_ids:
                    continue
                art = self._percept_registry.get_media(mid)
                if art is None:
                    continue
                if art.role == "overview":
                    if seen_overview:
                        continue
                    seen_overview = True
                seen_media_ids.add(mid)
                images.append(
                    {
                        "media_id": art.media_id,
                        "role": art.role,
                        "label": art.label,
                        "data_uri": art.data_uri,
                    }
                )

        return GenerationRequest(
            messages=messages,
            focus=packet.focus,
            stage=packet.stage,
            recent_texts=recent_texts,
            interrupted_prefix=interrupted_prefix,
            sleep=sleep,
            images=tuple(images),
        )

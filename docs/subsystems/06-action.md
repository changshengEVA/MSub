# 06 · 动作子系统（`ActionSubsystem`）

## 1. 定位与职责

`ActionSubsystem` 是主体对外产生言行副作用与执行异步工具调用的唯一出口，执行严格的模态过滤：**只认领 `SignalKind.VOLITION` 广播**，忽略所有内部 `THOUGHT`（从而让“只思考不开口的合法沉默”成为默认能力）。根据 `payload["tool"]` 分流：
- 无 `tool`（普通对外说话）：调用输出回调 `sink`，挂出 `（动作副本）正在说出：…`；
- 有 `tool`（真实外部异步工具执行，如 `clock`、`gmail_recent` / `gmail_search` 等；记忆检索与巩固已回归 `MemorySubsystem` 内生机制）：不进入说话列表，挂出 `（动作副本）正在调用工具[tool]：…`，通过 `ctx.spawn` 异步执行已注册工具，完成后经 `tool_result_sink` 回流至 `SensorySubsystem`（`stimulus_kind="tool"`）。

输出后立刻在舞台挂出高在场、极低张力的 `EFFERENCE_COPY` 动作副本，让当前现场知道“我刚刚正在做什么”。对应架构文档 [§4.4](../architecture/01-system-architecture.md#44-执行--动作子系统actionsubsystem)。

## 2. 产出的信号

默认值定义见 [action.py](../../src/msub/subsystems/action.py#L26-L56)：

| `kind` | `p0` | `u0` | `τP` | `τR` | `κ` | 计入短时现场 | `payload` 字段 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `efference_copy` | `0.85` | `0.04`（`< U_floor=0.12`） | 说话 `6000 ms` / 工具在途 `30000 ms`（完成即撤下） | `1000 ms` | `0.0` | 说话：`text`（`（动作副本）正在说出：…`）, `spoken_text`, `focus_id`；工具：`text`（`（动作副本）正在调用工具[tool]：…`）, `tool`, `tool_input`, `focus_id`（伴随动作副本生于台上：`stage_onset_ms = now`） |

> `u0 = 0.04 < U_floor`：顺利执行时**绝不抢夺聚光灯**，仅以高 `P`（初始贡献 `+0.17` 到 `Θ`）留在舞台上形成刚说完话时的自然话头压制。

## 3. 输入通道

- **外部配置**：
  - `set_sink(sink)`：注入动作输出回调 `sink(text, meta)`。在 `LabSession` 中，`sink` 把动作写入 trace `ACTION_OUTPUT` 并分发给订阅者（如 `ShellGateway`），`meta` 中包含 `output_id`、可选 `channel` / `emotion` / `reply_to`（工具调用额外携带 `"tool": tool_name`）。
  - **在途语音动作副本生命周期接口**（供 `ShellGateway` 根据外设回执维护）：
    - `hold_speech_output(output_id, in_flight_tau_p_ms=30000.0)`：外设开始流式播放时延长/刷新 `EFFERENCE_COPY` 并标记 `in_flight=True`；
    - `complete_speech_output(output_id, interrupted=..., spoken_text=...)`：播完后恢复短时衰减（`6s`）并标记 `delivered=True`；若中途被插嘴打断则改写 `EFFERENCE_COPY` 文本为实际已说出前缀；
    - `fail_speech_output(output_id, reason)`：目标通道离线、未指定通道或外设回报 `status="failed"` 时将副本标为 `failed=True` 并写明目标通道（`（动作副本）向[channel]外显发送受阻：…`），配合网关向文字感官回流 `stimulus_kind="system"` 且保留真实失败 `origin`。
    - `get_speech_copy_info(output_id)`：供网关只读查询在途副本绑定的 `channel` 与 `focus_id`。
  - `set_tool_result_sink(sink)`：注入异步工具结果回流回调 `sink(tool_name, result_text, meta)`。实验台中转入 `SensorySubsystem.ingest(..., channel="tool")`，与其他感官刺激平权参与舞台联想、线索触发与情景记忆巩固。
  - `register_tool(name, handler)`：注册同步或异步工具函数 `handler(text, meta) -> Awaitable[str | None] | str | None`；实验台默认注册时钟工具 `"clock"`（见 [clock_tool.py](../../src/msub/adapters/clock_tool.py)）、Gmail 工具组 `"gmail_recent"` / `"gmail_search"` / `"gmail_read"` / `"gmail_thread"` / `"gmail_draft"` / `"gmail_send"`（懒加载 OAuth 2.0 授权：只读工具保持 `gmail.readonly`，写草稿/发送按需升级 `gmail.compose`，且 `gmail_send` 受 `MSUB_GMAIL_ALLOW_SEND` 开关保护，详见 [gmail.py](../../src/msub/adapters/gmail.py)）、联网工具组 `"web_search"` / `"web_fetch"`（支持 Tavily / Brave / SearXNG 及零 Key DDG+Wikipedia 回退，含 SSRF 与重定向拦截，见 [web_tools.py](../../src/msub/adapters/web_tools.py)）、日程待办工具组 `"calendar_upcoming"` / `"calendar_add"` / `"calendar_done"`（默认每档位本地 `events.json` + `AGENDA.md`，可选 `MSUB_CALENDAR_BACKEND=gcal` 同步 Google Calendar v3，见 [calendar_tool.py](../../src/msub/adapters/calendar_tool.py)）以及免 Key 天气工具 `"weather"`（Open-Meteo 实时天气与降雨/骤降温预警，见 [weather_tool.py](../../src/msub/adapters/weather_tool.py)）。
- **广播反应（`on_broadcast`）**：
  - `packet.focus.kind != SignalKind.VOLITION` → 直接返回；
  - `packet.focus.kind == SignalKind.VOLITION` 且有 `tool` → 立即记录到 `self.tool_calls`、调用 `sink(..., {**meta, "tool": tool_name})`、发射工具 `EFFERENCE_COPY`，并在 `ctx.spawn` 中异步执行对应 handler，异常捕获后仍经 `tool_result_sink` 回传可读错误信息；
  - `packet.focus.kind == SignalKind.VOLITION` 且无 `tool` → 先经过**两阶段刹车窗守卫**：若 `focus.is_unclosed and focus.fired_count < 2` 则暂不外发（等待蓄力期满）；并以有界集合 `_executed_volition_ids` 做幂等防重，释放后记录 `self.outputs`、调用 `sink` 并发射说话 `EFFERENCE_COPY`。

## 4. 运转流程

![动作子系统模态过滤与动作副本流程](../assets/subsystems/06-action-flow.png)

## 5. 一个典型时间线

> **说明**：示例仅用于说明机制，不是系统必须达成的目标（INV-4，反补 Bug 式拟合）。

一条 `VOLITION` 在 `0 ms` 广播后生成的 `EFFERENCE_COPY`（`p0=0.85, u0=0.04, τP=6000ms`）按 [dynamics.py](../../src/msub/core/dynamics.py) 实算：

| 时刻 `t` | `P(t)` | `U(t)` | 对 `Θ(t)` 的额外贡献（`β·P`） |
| --- | --- | --- | --- |
| `0 ms` | `0.8500` | `0.0400` | `+0.1700` |
| `3000 ms` | `0.5156` | `0.0243` | `+0.1031` |
| `6000 ms` | `0.3127` | `0.0147` | `+0.0625` |
| `12000 ms` | `0.1150` | `0.0054` | `+0.0230` |
| `22498 ms` | `0.0200` | `0.0009` | `0.0000`（回收） |

## 6. 与其他子系统的交互

- **接收**：仅认领来自 `ReasoningSubsystem` 的 `VOLITION`；
- **引发**：`EFFERENCE_COPY` 在接下来的 `22.5 s` 内留在 `Stage` 快照中，一方面抬高 `Θ` 挡住说话后的微弱杂音，另一方面让下一轮推理流知道自己刚说过什么。

## 7. 可观测性

- **Trace 事件**：`ACTION_OUTPUT`（由 `LabSession` sink 写入）、`SIGNAL_EMITTED`（`efference_copy`）、`SIGNAL_REMOVED`。
- **实验台表现**：舞台左上玫红节点 `动作`（`#FB7185` / `#E11D48`）；心智长卷记为 `▶ 对外说出：…`；由于 `U < U_floor`，在柱状图上几乎始终贴近底部而 `P` 柱较高。

## 8. 已知局限与待实验问题

- **未接入真实物理自听（reafference audio）**：自己说出的内容目前仅通过 `EFFERENCE_COPY`（含播放/打断/失败状态）留在舞台上，不经麦克风重传入自听。

## 9. 代码索引

- 源码：[action.py](../../src/msub/subsystems/action.py)
- 接入点：[session.py](../../src/msub/lab/session.py)
- 测试：[test_invariants.py](../../tests/test_invariants.py) · [lab_smoke.py](../../scripts/lab_smoke.py)


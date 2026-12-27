# 03 · 意识流子系统（`ConsciousnessSubsystem`）

## 1. 定位与职责

`ConsciousnessSubsystem` 是嵌在舞台内部的流式自回归意识模块（而非顶层调度器）。它在 `IDLE` / `STREAMING` 双态间切换：收到广播时启动（或中断续写）后端流式生成，按 `<thought>` / `<volition>` 标签切片吐回舞台，并用**接力棒闭合**与**基于 `P(t)` 的视野裁剪**维持与舞台一致的记忆边界。对应架构文档 [§4.7](../architecture/01-system-architecture.md#47-舞台内意识流模块consciousnesssubsystem)。

## 2. 产出的信号

参数定义见 [stream_engine.py](../../src/m_agent/subsystems/consciousness/stream_engine.py#L127-L153)：

| `kind` | `p0` | `u0` | `τP` | `τR` | `κ` | `payload` 字段 |
| --- | --- | --- | --- | --- | --- | --- |
| `thought` | `0.80` | `0.45` | `30000 ms` | `3000 ms` | `open="1"` 时 `0.50`，否则 `0.0` | `text`, `open`, `reply_to`, `gen_id` |
| `volition`（工具调用） | `0.80` | `0.82` | `20000 ms` | `3000 ms` | `0.0` | `text`, `open`, `reply_to`, `gen_id`, `tool` |
| `volition`（对外发言，默认开启刹车窗） | `0.80` | `0.82` | `20000 ms` | `1150 ms`（可配 `volition_gate_tau_r_ms`） | `0.96`（`τκ = max(20000, 22 * τR)`，峰值 `~0.795 > Θ_max=0.78`） | `text`, `open`, `reply_to`, `gen_id`, 可选 `channel`, `emotion`, `withdrawn`, `interrupted_by` |

## 3. 输入通道

- **没有外部注入 API**：它只响应全局广播（内部持有私有 `WorkingMemoryBuffer` 与 `_pending_volitions`）。
- **固有起笔潜伏期（`startup_latency_ms = 250`）**：将运行态细化为 `IDLE` / `is_pending_start`（潜伏等待态，`is_streaming` 仍为 `False`）/ `is_streaming`（正式吐 token 态）。收到触发广播时先异步等待 `startup_latency_ms`；若潜伏期内再收到新广播（如 `1~2 ms` 内赶到的实体图谱消歧回声或用户连发短句），直接取消旧潜伏句柄并用最新 `BroadcastPacket` 合流重启等待——**不发起废 API 请求、不误记 `STREAM_INTERRUPTED`、并保留原 `SENSORY_ONSET` 的 `reply_to` 与刹车撤回/接力棒状态**。正式进入 `is_streaming` 后再被打断仍走 `on_interrupt_broadcast` 立即续写。
- **响应规则 `_should_respond` 与 `<volition>` 刹车窗（Free Won't）**：
  - **两阶段越线**：普通对外发言 `VOLITION` 以 `p0=0.80, u0=0.82, kappa=0.96, tau_r_ms=1150.0, tau_kappa_ms=max(20000, 22*tau_r_ms)` 发射（峰值 `~0.795 > theta_max=0.78`，避免忙时死锁，常规 `<thought>+<volition>` 对话舞台实际冷静期约 **`~1.0 s`**，相比 `550 ms` 额外多留约 `+500 ms` 冷静期）：
    - 第 1 次越线（`fired_count == 1`，预备态）：广播给全部子系统知悉“话到嘴边”，自身不中断、不重启生成，`ActionSubsystem` 按兵不动；
    - 蓄力期内若无人拦截，第 2 次越线（`fired_count >= 2`）：`ActionSubsystem` 正式发送，自身置 `env.kappa = 0.0` 合法闭合、清空待发记录且绝不自激重启生成；
    - 蓄力期内若高优外部广播（如 `PolicySubsystem` 的 `u0=0.90` 或主人插话 `u0=0.85`）刺穿 `Θ(t)`：立即撤回待发 `VOLITION`（置 `kappa=0.0`、`withdrawn=True` 并在工作记忆标为 `[话到嘴边已撤回]`），把撤回提示带入新一轮思考由意识流自主决定保持沉默或重拟发言。低优噪音（`u0=0.58`）在正常思考+发言蓄力期内被 `Θ(t)` 天然挡在门外。
  - **未闭合思考回弹**：自身信号中仅 `SignalKind.THOUGHT` 且 `kappa > 0 and fired_count >= 2` 时才触发接力棒回弹；所有 `VOLITION` 与已闭合 `THOUGHT` 绝不触发自激循环。
- **打断续写 `on_interrupt_broadcast`**（仅当 `is_streaming == True` 时由容器路由）：先清理任何残留潜伏句柄、记录 `WorkingMemoryBuffer`、处理自身 `VOLITION` 两次越线与外部高优撤回，再取消旧生成协程、异步 `aclose()` 旧生成器、记录 `STREAM_INTERRUPTED`（含保留的原始文本前缀），以 `interrupted_prefix` 立即调用后端续写（句中续写不再额外停顿 `250 ms`）。
- **双层现实底座与视野裁剪 `ContextPruner`**（[context_pruner.py](../../src/m_agent/subsystems/consciousness/context_pruner.py)）：
  - **双层 System Prompt**（不进 Stage、不抬高 `Θ(t)`）：先由网关汇总生成 `【客观现实与感官底座】`（在线/缺失感官模态限制、Bot 自身账号/昵称标识）与 `【当前在线外显通道】`（标注 `[1对1专属私聊]` 或 `[多人公开群聊]` 拓扑）；再追加可塑的 `【主体人格与表达底色】`（`persona.md`）。无外设/无人格时 `build_system_prompt(None)` 原样返回 `SYSTEM_PROMPT`。
  - **短步 `<thought>` 引导**：提示每次 `<thought>` 尽量简短聚焦 1～2 句、每次只推进一小步思考，便于内部联想与行为准则随时介入。
  - **结构化源监控渲染**：当 `SENSORY_ONSET` 含 `sender_name` / `sender_role` / `channel_scope` 元信息时，将通道、发言者（如 `思妹饭(主人)`、`[某昵称](群成员)`）与正文隔离展示，杜绝群友恶意昵称伪装系统公告。
  - **自身近期 `VOLITION` 状态区分**：区分 `[拟发往 ...（待发）]`、`[话到嘴边已撤回，未发往 ...]`、`[发往 ... 受阻未送达]` 与 `[已提交发往 ...]`；工具调用仍标 `[已调用工具 xxx]`。
  - **基于 `P(t)` 的舞台视野**：`Stage` 与仍在场念头仍严格按 `P(t) > P_MIN` 裁剪，排除当前 `Focus` 与内部 `signal_id`。
- **私有短时工作记忆窗 `WorkingMemoryBuffer`**（[working_memory.py](../../src/m_agent/subsystems/consciousness/working_memory.py)）：
  - 与 `P(t)` 彻底解耦：纯内部私有滑动缓冲（默认 `window_ms=10min`、`max_items=24`、`per_channel_min=4`），基于 `ctx.now_ms()` 记录外部感知、待发/已提交/撤回的 `VOLITION`、发送受阻副本、准则提醒与未决挂念 `THOUGHT`（不堆积纯闭合内部碎念），**不发射信号、不计入 `∑P`、不抬高 `Θ(t)`**。
  - 支持同通道连续低信息占位符（如 `[动画表情]` / `[图片]`）自动折叠为计数项、分通道保底配额防群刷屏挤掉私聊、相对时间标注（如 `2分钟前`），并与当前 `Focus` / `Stage` / 仍在场自身念头去重。
- **标签解析 `ClauseParser`**（[clause_parser.py](../../src/m_agent/subsystems/consciousness/clause_parser.py)）：解析 `<thought>` 与 `<volition>` 及属性 `open="1|true|yes"`、`tool="..."`、`channel="..."`、`emotion="..."`；标签外的纯文本在句末标点（`。！？!?\n`）或 `flush()` 时退化为 `thought`。
- **延迟单话头接力棒**：同一生成链路或回弹时，仅在产出下一句新子句进入 `_handle_clause` 的瞬间，将局部 `baton_env.kappa` 置为 `0.0`。

## 4. 运转流程

![意识流子系统流式状态机与中断续写流程](../assets/subsystems/03-consciousness-flow.png)

## 5. 一个典型时间线

> **说明**：示例仅用于说明机制，不是系统必须达成的目标（INV-4，反补 Bug 式拟合）。

使用 `TemplateBackend(pace_ms=600)` 挂载感官 + 意识流 + 动作三个子系统，在 `0 ms` 注入 `dialog` 文本 `"三苏祠怎么走？"`，按内核实跑轨迹：

| 时刻 `t` | 事件 | 说明 |
| --- | --- | --- |
| `0 ms` | `IGNITION_BROADCAST` `sensory:1` | `U=0.85, Θ=0.30` |
| `0 ms` | `SIGNAL_EMITTED` `consciousness:1` | `<thought open="1">`，初始 `U=0.45`，暂被 `Θ` 压制（`sensory+thought` 抬高了门槛） |
| `523 ms` | `IGNITION_BROADCAST` `consciousness:1` | 随感官衰减 `Θ` 回落至 `0.442`，未闭合默念越线广播（`U=0.442`） |
| `600 ms` | `KAPPA_CLOSED` `consciousness:1` | 产出下一句 `volition` 时，接力棒把前驱 `consciousness:1` 的 `κ ← 0` |
| `600 ms` | `IGNITION_BROADCAST` `consciousness:2` | `<volition>` 以 `U=0.60, Θ=0.60` 夺冠广播 |
| `600 ms` | `SIGNAL_EMITTED` `action:1` | `ActionSubsystem` 认领 `VOLITION` 并挂出动作副本 |

## 6. 与其他子系统的交互

- **接收**：感官、记忆、临时意图、长期倾向以及自身未闭合回弹；
- **引发**：`VOLITION` 会被 `ActionSubsystem` 认领执行；`THOUGHT` 与 `VOLITION` 均会被 `MemorySubsystem` 自治编码并联想（未闭合求索型 `THOUGHT` 还可触发内生档案深回想）；`IntentionSubsystem` / `DriveSubsystem` 通过两级本地自治判定监听广播，自主推进保鲜或闭合 `κ ← 0`。

## 7. 可观测性

- **Trace 事件**：`SIGNAL_EMITTED`（`thought` / `volition`）、`IGNITION_BROADCAST`、`KAPPA_CLOSED`、`STREAM_INTERRUPTED`（含 `prefix_len` 与 `prefix`）、`ENVELOPE_UPDATED`、`SIGNAL_REMOVED`。
- **实验台表现**：舞台右下紫色节点 `意识流`（`#A78BFA` / `#7C3AED`）；时间轴「产出」泳道空心圆代表 `thought`、实心方块代表 `volition`；心智长卷分别标为 `<thought>`（斜体）与 `<volition>`（粗体）；衰减蒸发后条目呈现淡出删除线。

## 8. v1 已知局限与待实验问题

- **`TemplateBackend` 是占位模板**：[backends.py](../../src/m_agent/subsystems/consciousness/backends.py#L26-L52) 不调用真实 LLM；真实行为需用 `--backend llm` 接 `OpenAIStreamBackend` 实验观察。
- **单次生成有 6 句工程上限**：`max_clauses_per_generation=6`（[stream_engine.py](../../src/m_agent/subsystems/consciousness/stream_engine.py#L23-L30)），这是防失控的工程截断，**不是理论规则**。
- **意识流不能自己创建新的 `EPISODIC_INTENTION`**：v1 中临时意图只能由实验者或轨道注入；“意图从何处自发产生”是待实验讨论的下一步问题。
- **忽略自身已闭合信号**：这是当前的防空转工程约束（对应灰盒 3），未来需用真实 LLM 实验检验是否过度压制了连贯自省。

## 9. 代码索引

- 源码：[stream_engine.py](../../src/m_agent/subsystems/consciousness/stream_engine.py) · [clause_parser.py](../../src/m_agent/subsystems/consciousness/clause_parser.py) · [context_pruner.py](../../src/m_agent/subsystems/consciousness/context_pruner.py) · [backends.py](../../src/m_agent/subsystems/consciousness/backends.py)
- 真实 LLM 适配器：[llm_stream.py](../../src/m_agent/adapters/llm_stream.py)
- 测试：[test_invariants.py](../../tests/test_invariants.py)（不变量 6 与中断/接力棒测试）


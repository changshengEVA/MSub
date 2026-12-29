# MSub 子系统机制文档索引

本目录按**实际已落地的 v1 源码**（`src/msub/`）逐一说明无意识容器、九个平权异步子系统以及本地 `Shell Gateway` 外壳网关的运转机制。理论总纲与接口冻结规范见 [01 号架构规范](../architecture/01-system-architecture.md)。

> **唯一通信约定（INV-1）**：九个子系统之间**没有任何直接引用或方法调用**；跨模块交互有且仅有全局广播总线（`BroadcastPacket`）这一条只读通道。

---

## 阅读顺序

1. [00 · 无意识容器与阀门](00-container.md)（运转中枢：`evaluate` 循环、原子点火、`t_cross` 求解、`IDLE_SLEEP`、trace diff 与 `Calibrator` 钩子）
2. [01 · 感官子系统家族（文字 / 视觉 / 听觉）](01-sensory.md)（三个独立平权的外部刺激入口）
3. [02 · 记忆子系统（MemorySubsystem v2）](02-memory.md)（结构化情景库、实体知识图谱、事件边界建构巩固、三态检索与审慎强化）
4. [03 · 推理流子系统（ReasoningSubsystem）](03-reasoning.md)（嵌于意识舞台内的流式符号/概念推理与言语组织模块：起笔潜伏合流、流式状态机、中断续写、双层现实底座、私有短时工作记忆窗与 `<volition>` 刹车窗）
5. [04 · 临时意图子系统（IntentionSubsystem）](04-intention.md)（分钟～小时级未竟任务、内生立项、进展伴随上台与线索点火）
6. [05 · 长期倾向子系统（DriveSubsystem）](05-drive.md)（周～月级底色驱力与静夜自然唤醒）
7. [06 · 动作子系统（ActionSubsystem）](06-action.md)（仅认领 `VOLITION`、两阶段刹车守卫、多通道外显、在途/受阻副本与工具执行）
8. [07 · 外壳网关（ShellGateway）](07-shell-gateway.md)（零依赖本地双向 WebSocket 网关、通道拓扑声明、失败回流与多壳并发协议）
9. [08 · 行为准则与经验子系统（PolicySubsystem）](08-policy.md)（静默潜伏准则、权威防注入、刹车窗撞线拦截、短不应期与踩坑经验沉淀）

---

## 公共信号包络（`SignalEnvelope`）

所有子系统向舞台投放的信号共享同一数据结构，定义见 [signals.py](../../src/msub/contracts/signals.py#L22-L39)：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `signal_id` | `str` | 唯一标识，由 `BaseSubsystem._next_id()` 生成，格式 `"{source}:{seq}"` |
| `source` | `str` | 所属子系统名称（如 `"sensory_text"`、`"sensory_vision"`、`"sensory_audio"`、`"reasoning"`） |
| `kind` | `SignalKind` | 信号模态：`sensory_onset` / `memory_echo` / `efference_copy` / `thought` / `volition` / `episodic_intention` / `long_term_drive` / `policy_signal` / `custom` |
| `onset_ms` | `int` | 当前活跃起点（单调毫秒）；推进刷新或线索重武装时会更新 |
| `p0` | `float` | 初始在场痕迹强度 `[0, 1]` |
| `u0` | `float` | 首次广播前的初始竞选张力 `[0, 1]` |
| `tau_p_ms` | `float` | 台上工作记忆在场痕迹衰减时间常数（ms，`> 0`） |
| `tau_r_ms` | `float` | 广播放电后的不应期恢复时间常数（ms，`> 0`） |
| `kappa` | `float` | 动态未闭合挂念系数 `[0, 1]`；`0` 表示一次性报信/已闭合，放电后不再回充 |
| `tau_kappa_ms` | `float \| None` | 台下挂念衰减时间常数（ms；为 `None` 时默认复用 `tau_p_ms`，临时意图为 `2h`，长期倾向为 `30d`） |
| `stage_onset_ms` | `int \| None` | 最近一次赢得广播真正上台的时刻（伴随动作副本生于台上）；为 `None` 时 `P(t) == 0.0` |
| `payload` | `Any` | 可 JSON 序列化的 Mapping，约定至少含 `"text": str`（广播时被 `MappingProxyType` 冻结） |
| `fired_count` | `int` | 已被容器广播放电的次数 |
| `last_fired_ms` | `int \| None` | 最近一次广播放电时刻（ms） |

广播冻结快照 `StageItemSnapshot` 亦只读暴露 `fired_count: int = 1`，反映该信号截至本次广播（含本次点火）的累计放电次数，供 `ActionSubsystem`、`PolicySubsystem` 与 `ReasoningSubsystem` 协同判定 `<volition>` 的预备态（`1`）与释放态（`>= 2`）。

---

## 核心动力学三公式

实现见 [dynamics.py](../../src/msub/core/dynamics.py)，默认参数 `ValveParams(u_floor=0.12, beta=0.20, theta_max=0.78, p_min=0.02)`：

1. **台上在场痕迹 `P_i(t)`**（仅在赢得广播激活 `stage_onset_ms` 后演化；未上台者恒为 `0`，决定是否驻留 `Stage` 快照）：
   $$P_i(t) = \begin{cases} p_0 \cdot \exp\!\left(-\dfrac{\max(0,\, t - t_{\text{stage}})}{\tau_P}\right), & t_{\text{stage}} \neq \varnothing \\ 0, & t_{\text{stage}} = \varnothing \end{cases}$$

2. **台下挂念张力 `κ_i(t)`**（管回弹天花板，闭合时置 `kappa ← 0` 立即归零）：
   $$\kappa_i(t) = \kappa_0 \cdot \exp\!\left(-\frac{\max(0,\, t - t_{\text{onset}})}{\tau_\kappa}\right)$$
   当包络综合存活度 `vitality(t) = max(P_i(t), κ_i(t), U_i(t) if 未放电) <= P_min = 0.02` 时，在 `observe_envelopes` 时被惰性回收。

3. **竞选张力 `U_i(t)`**（决定是否赢得聚光灯触发广播）：
   - 首次充放电/慢充锚定前（`last_fired_ms is None`）：
     $$U_i(t) = u_0 \cdot \exp\!\left(-\frac{\max(0,\, t - t_{\text{onset}})}{\tau_\kappa}\right)$$
   - 放电或慢充锚定之后（`last_fired_ms is not None`）：
     $$U_i(t) = \kappa_i(t) \cdot \left(1 - \exp\!\left(-\frac{\max(0,\, t - t_{\text{fire}})}{\tau_R}\right)\right)$$
   - 若 $\kappa_0 \le 0$，放电后 $U_i(t) \equiv 0$（绝不重播）。

4. **无状态实时门槛 `Θ(t)`**（彻底移除 `include_in_short_stage` 特判）：
   $$\Theta(t) = \min\!\left(\Theta_{\max},\; U_{\text{floor}} + \beta \sum_{j:\, P_j(t) > P_{\min}} P_j(t)\right)$$

---

## 信号生命周期总览

![信号生命周期总览](../assets/subsystems/signal-lifecycle.png)


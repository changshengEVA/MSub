# 08 · 行为准则与经验子系统（`PolicySubsystem`）

## 1. 定位与职责

`PolicySubsystem`（[policy.py](../../src/m_agent/subsystems/policy.py)）是独立平权的第 9 个子系统，负责承载**行为准则约束**（如“主人要求不要在某个群里发言”）与**短期踩坑避障经验**（如“某群当前发送受阻，暂停继续发送”）。它平时彻底静默潜伏于台下，仅在意识流起念或对外发言 `VOLITION` 停留在刹车窗（`fired_count == 1`）时极速撞线拦截，守住 `INV-1 ~ INV-4`。

## 2. 产出的信号与动力学参数

| `kind` | 状态 | `p0` | `u0` | `τP` | `τκ` | `τR` | `κ` | `stage_onset_ms` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `policy_signal` | 潜伏态 | `0.85` | `0.0` | `20 s` | 约束 `6 h` / 经验 `30 min` | `1 s` | `0.05`（严格满足 `P_MIN(0.02) < κ < U_floor(0.12)`） | `None`（台下 `P=0`，不抬高 `Θ(t)`、不泄露进 Stage、不妨碍 `IDLE_SLEEP`） |
| `policy_signal` | 拦截点火态 | `0.85` | `0.90`（刺穿 `Θ_max=0.78` 及刹车窗） | `20 s` | 同上 | `1 s` | `0.05`（单次放电后自动回落潜伏，绝不二次自发回弹） | 点火瞬间上台 |

`payload` 结构：`text`（`（准则提醒）{rule}`）、`rule`、`scope_channel`、`scope_type`（`group`/`private`/空）、`action_ban`（`speak`/`general`）、`kind`（`constraint`/`experience`）、`trigger_cues`、`hit_count`、`source_origin`、`authority`。

## 3. 权威来源防注入、内生立项与解除

- **防群友注入边界**：`constraint` 规则仅接受 `sender_role == "owner"`（私聊或群内主人本人）或非群聊私聊 `dialog` 的立项与解除；公开群聊中普通群成员（`member`）的任何指令注入一律忽略。
- **自动经验沉淀**：监听 `SENSORY_ONSET(channel="system", delivery_error=True)` 与 `EFFERENCE_COPY(failed=True)`，自动针对失败目标通道沉淀 `kind="experience", action_ban="speak"` 短期避障经验（默认 `30 min` 衰减）。
- **提取与覆写/解除**：提供离线确定性 `RulePolicyExtractor` 与线上 `LLMPolicyExtractor`（预筛 `_POLICY_HINT_RE` 后按需调用，异常降级规则版）。同作用域新规则覆盖旧规则；权威解除指令（如“现在可以在群里说话了”）自动将旧项 `kappa ← 0.0` 自闭合。

## 4. 两级冲突判定与防死循环拦车三道保险

监听对象为**预备态对外发言 `VOLITION`**（`fired_count == 1` 且无 `tool`、未 `withdrawn`）与非空 `THOUGHT`：

1. **零延迟直判（通道禁言 `action_ban == "speak"`）**：对预备态 `VOLITION` 直接比对 `target_ch` 与 `scope_channel` / `scope_type`（0ms 同步触发 `u0=0.90` 撞穿 `~1.0 s` 刹车窗）。向非受限通道（如私聊 `im_qq`）解释“我没在群里说话”因目标通道不匹配直接放行，零误拦。
2. **异步粗筛 + 冲突核验**：对 `THOUGHT` 及通用约束（`general`），经 `trigger_cues` / `RelevanceScorer` 粗筛后由 `RuleConflictJudge` / `LLMConflictJudge`（`0.75s` 短超时降级规则版）区分“合规复述/沉默”与“真正违背”。
3. **防死循环三道保险**：维护 `refractory_ms = 20_000` 短不应期，并检查该提醒是否仍显著在场（`presence_p >= 0.30`，避免微弱残余尾迹将不应期拉长至 75s）；同一话头已提醒过后，若意识流权衡坚持再次发言，不再二次拦截，把最终拍板权还给舞台内的意识流。

## 5. 可观测性与经验导出

- **跨重启持久化**：在 `LabSession` 中默认落盘至 `<data_dir>/memory/policies.json`（随 `memory/` 目录一同被档位克隆/重置）。遵循 `INV-2`（零裸墙钟读取）：保存时写入 `saved_sim_ms` 与衰减后的当前 `kappa`，`bind()` 恢复时若当前时钟向前推进则按 `tau_kappa_ms` 自然衰减过期，若会话从 `START_SIM_MS` 全新重启则以保存的 `kappa` 重新潜伏就绪。
- **API**：`add(...)`、`close(signal_id)`、`lift(...)`、`clear()`、`set_reality_state(...)`、`export_experiences(now_ms=None)`（导出包含 `hit_count`、`rule`、`kind`、`scope_channel`、`source_origin` 的结构化记录，为未来离线睡眠巩固预留接口）。
- **实验台**：粉色节点 `行为准则`（`#F472B6` / `#DB2777`），「挂念·暗流」列表实时展示潜伏/命中项并支持手动闭合；`cmd="add_policy"` 支持实验台注入。

## 6. 代码索引

- 源码：[policy.py](../../src/m_agent/subsystems/policy.py)
- 接入点：[session.py](../../src/m_agent/lab/session.py) · [trace-mirror.js](../../src/m_agent/lab/static/trace-mirror.js) · [lab.js](../../src/m_agent/lab/static/lab.js)
- 测试：[test_architecture_evolution.py](../../tests/test_architecture_evolution.py)

# 02 · 记忆子系统（`MemorySubsystem` v2）

## 1. 定位与职责

在短时工作记忆（`WorkingMemoryBuffer`）、在途任务进度（`IntentionSubsystem`）与短期行为准则（`PolicySubsystem`）各司其职后，`MemorySubsystem` 回归纯粹的**长期回溯记忆**：由**结构化情景事件库**（`EpisodicEvent`）、严格分离的**实体知识图谱**（`EntityKnowledgeGraph`）、**事件边界建构式巩固器**（`Consolidator`）与**三态运转检索 + 审慎提取强化**组成，全链路经由全局广播总线 `BroadcastBus` 与意识流 `250 ms` 起笔潜伏期自然合流（严守 `INV-1 ~ INV-4`）。

> **存储铁律**：事件绝不存图谱；实体、别名、稳定属性与实体间稳定关系才存图谱，并以轻量 `evidence_ids` 指针回指情景 `event_id`。`on_broadcast` 绝不绕过巩固器直接写图谱。

## 2. 双存储底座与模块结构

- **情景事件库**（[memory_episodic.py](../../src/m_agent/subsystems/memory_episodic.py)）：
  - `EpisodicEvent` 字段：`event_id`、`created_ms`、`channel`、`entities`、`fact`（第三人称纯净客观事实）、`tone`（情绪/主观底色，与 `fact` 严格分离）、`embedding`（仅对干净 `fact` 编码向量）、`stability_ms`、`last_active_ms`、`reinforce_count`、`seeded`、`archive_id`、`source_signal_ids`。
  - `KeywordMemoryStore`（`default_threshold=0.25`, `default_min_margin=0.06`）与 `EmbeddingMemoryStore`（`default_threshold=0.56`, `default_min_margin=0.08`）。
  - 落盘 `data/envs/<name>/memory/entries.jsonl`，启动时平滑兼容加载旧版仅有 `entry_id / text / embedding / meta` 的 v1 记录。
- **实体知识图谱**（[memory_graph.py](../../src/m_agent/subsystems/memory_graph.py)）：
  - 仅允许 `person / self / channel / concept` 四类实体节点（拒绝 `"event"` 等非法类型），写入属性/关系强制要求非空 `evidence_ids`。
  - **来源可信度防污染**：`system_verified (0.95)`、`owner_direct (0.90)`、`self_committed (0.80)`、`corroborated (0.75)`、`contact_direct (0.65)`、`group_unverified (<=0.25)`；普通群友单次口嗨无法覆写高置信属性或绑定受保护别名（如 `"主人"`），低置信未印证项（`<0.45`）按 `6h` 时间常数衰减清理。
  - 属性变更走 `superseded_by` 演化留痕，原子持久化至 `data/envs/<name>/memory/knowledge_graph.json`。
  - 纯内存微秒级 `match_entities()`、`query_1hop()` 与 `spread_2hop()`（零网络 I/O）。
- **事件边界建构式巩固器**（[memory_consolidator.py](../../src/m_agent/subsystems/memory_consolidator.py)）与 **档案库**（[archive.py](../../src/m_agent/subsystems/archive.py)）：
  - 原始原料缓冲收录 `SENSORY_ONSET`、`THOUGHT`、`VOLITION`（**含 `<volition tool="...">` 原文**，两阶段越线按 `signal_id` 去重）、受阻/打断 `EFFERENCE_COPY` 与已闭合 `EPISODIC_INTENTION`；**排除 `MEMORY_ECHO` 与 `POLICY_SIGNAL`**，斩断回声自激繁殖。
  - 三种自然切幕边界：静默收束（默认 `episode_settle_ms=30 s`，兼容 `episode_gap_ms`）、外部活跃通道切换或 `Intention` 闭合、容量/时长上限（`24` 条或 `120 s`）。
  - `RuleConsolidator`（离线零 I/O）与 `LLMConsolidator`（线上异步建构，异常降级规则版）共同执行**信息增益门控**（零业务字符串黑名单）：纯占位刷屏/重复沉默直接产出空集合法遗忘；主体沉默但外界出现高显著新事实时仍提炼客观事件；将 `<volition tool="...">` 与对应工具返回合并转述为客观事实并同步归档至净化后的 `sim-day-NNN.md`。

## 3. 产出的信号与三态运转检索

| `kind` | 姿态 | `p0` | `u0` | `τP` | `κ` | 典型文本格式 |
| --- | --- | --- | --- | --- | --- | --- |
| `memory_echo` | 姿态 1：实体首次出场消歧（微秒级） | `0.70` | `0.78` | `20 s` | `0.0` | `（实体认知）「思妹饭Month3Day3」即「主人」（当前项目=调试 M-Agent）` |
| `memory_echo` | 姿态 2：图谱引导情景模式补全 | `0.70` | `0.30 + 0.55×norm`（台上已高度重合时 `×0.22`） | `20 s` | `0.0` | `（记忆回声 · 约45分钟前 · QQ私聊）{fact}` |
| `memory_echo` | 姿态 3：主动深回想 / 静夜 Drive 扩散 | `0.70` | `0.68` | `20 s` | `0.0` | `（记忆回声 · 约N天前）{fact}`（含 `deep_recall=True`） |

- **工具调用边界**：`<volition tool="...">` 进入原料缓冲供客观巩固转述，现阶段工程妥协暂不对该指令本身触发检索。
- **姿态 1（路线 B 消歧）**：微秒级只读查询 `EntityKnowledgeGraph`，命中高置信实体且距上次消歧超过 `entity_mention_cooldown_ms`（默认 `10 min`）且不在当前 `Stage` 时，以 `u0=0.78` 发射 `entity_cognition`，抢在意识流 `250 ms` 起笔潜伏期内自然合流。
- **姿态 2（峰值区分度 Margin）**：激活实体轻量加权（`+0.08`）；活跃池条目数 `>= 4` 时强制要求 `score >= threshold` **且** `margin = top1_score - background_median >= min_margin`，低信息熵平顶查询无需黑名单自然落选；输出严格使用第三人称过去时态并附相对时间与通道。
- **姿态 3（2-hop + Archive 深回想）**：焦点为未决 `<thought open="1">` 或 `LONG_TERM_DRIVE` 时放宽 Margin 约束，先做图谱 2-hop 扩散，再联动检索活跃情景库与 `ArchiveStore` FTS5，陈年旧事命中后复活写回活跃池。

## 4. 审慎提取强化与睡眠导出

- **60 s 采纳验证**：情景 `MEMORY_ECHO` 发射时不立即调用 `touch()`，而是进入 `reinforcement_window_ms = 60 s` 待验证队列；仅当随后意识流 `THOUGHT` / 已释放 `VOLITION` 与其语义相关（`keyword_relevance >= 0.22` 或 `reply_to` 命中）时，才强化 `stability_ms *= 1.35`、`reinforce_count += 1` 并提升关联图谱边置信度。
- **睡眠巩固导出接口**：`MemorySubsystem.export_sleep_candidates(now_ms, min_reinforce_count=2, min_graph_confidence=0.75)` 输出高价值情景事件与高置信图谱属性/关系，与 `PolicySubsystem.export_experiences()` 对齐同一离线睡眠数据面。

## 5. 代码索引

- 源码：[memory.py](../../src/m_agent/subsystems/memory.py) · [memory_episodic.py](../../src/m_agent/subsystems/memory_episodic.py) · [memory_graph.py](../../src/m_agent/subsystems/memory_graph.py) · [memory_consolidator.py](../../src/m_agent/subsystems/memory_consolidator.py) · [archive.py](../../src/m_agent/subsystems/archive.py)
- 测试：[test_memory_v2.py](../../tests/test_memory_v2.py) · [test_memory_and_tools.py](../../tests/test_memory_and_tools.py) · [test_gmail_and_stage.py](../../tests/test_gmail_and_stage.py) · [test_invariants.py](../../tests/test_invariants.py)

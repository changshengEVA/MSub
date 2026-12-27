<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/msub-hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/msub-hero-light.svg" />
  <img alt="MSub — MindSubstrata" src="docs/assets/msub-hero-dark.svg" width="100%" />
</picture>

**承载连续心智的无意识基底与去中心化认知运行时**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-334155?style=flat-square&labelColor=1e293b&logo=python&logoColor=94a3b8)
![Zero Dependencies](https://img.shields.io/badge/Runtime%20Deps-0%20(Stdlib%20Only)-334155?style=flat-square&labelColor=1e293b)
![Continuous Time](https://img.shields.io/badge/Dynamics-Continuous%20%CE%94t-334155?style=flat-square&labelColor=1e293b)
![License MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square&labelColor=1e293b)

连续物理时间 `(P, U, κ, Θ)` · 无状态门槛点火 · 零固定轮询 · 一脑多壳（Desktop / QQ / Web Lab）

</div>

---

## 核心理念：撕掉拟人补丁，撤掉舞台上的总导演

今天绝大多数试图让 Agent“更像人”的工程实践都在做**表象拟合**：等用户说完硬加 3 秒防抖、被打断后维护显式任务挂起表、想要“主动关切”就在后台塞一个随机倒计时闹钟到点没话找话。

**MSub（MindSubstrata）** 做了一次彻底的结构反转——**撤掉舞台正上方“大模型总导演”的宝座**，把当代自回归 LLM 降格为嵌在无意识基础设施容器内部的一个**平权异步意识流子系统**：

> **当代 LLM 真正缺失的不是推理或取舍能力，而是推理之外的整套无意识基底。**

![MSub 去中心化系统架构图](docs/assets/m-agent-architecture-v1.1.jpg)

---

## 四大自然涌现现象（零业务 `if-else` 特判）

容器层只实现普适的连续时间物理法则，以下行为均从 `(P, U, κ, Θ)` 动力学中自然涌现：

| 涌现现象 | 底层机制 | 外显体验 |
| --- | --- | --- |
| **句中打断与事后回接** | 高 `U` 感官脉冲直接刺穿实时门槛 `Θ(t)`，流式意识在半句话中途吸纳新广播续写；交谈期高企的余音压制后台任务，对话停歇退潮后未竟临时意图自动回充越线 | 零防抖、零显式任务挂起表，自然改口又记得回接正事 |
| **“话到嘴边咽回去”的刹车窗** | `<volition>` 需两次越线方才外显释放（中间留有 `~1.0s` 蓄力窗）；若窗内对方补话或潜伏 `PolicySubsystem` 以高张力撞线（`u0 = 0.90` 穿透 `Θ_max = 0.78`），原发言当场撤回 | 克制的表达分寸感（*Free Won't*），而非生硬事后屏蔽 |
| **合法沉默与内在独白** | 意识产出分流为 `<thought>`（内心默念，动作模块不认领）与 `<volition>`（外显言行意向） | 允许“只是在场想一想”，不必每条消息都强行服务交付 |
| **无随机闹钟的静夜真实关切** | 长期挂念张力轻，白天让位于日常忙碌；夜深外界归零、`Θ(t)` 退回底噪 `U_floor = 0.12` 时自然越线唤醒记忆回声链；记忆入不应期后触发 `IDLE_SLEEP` | 没有一行随机定时搭话代码，无候选越线时 `0` 定时器、`0` 轮询彻底休眠 |

---

## 底层动力学与四条架构硬红线

每条投放到舞台暂存区的信号遵循闭式连续时间指数演化（源码见 [dynamics.py](src/msub/core/dynamics.py)）：

- **台上在场痕迹 `P(t)`**：`p0 · exp(-(t - t_stage) / τ_P)`（未上台时恒为 `0`），决定是否驻留只读广播快照 `Stage`。
- **台下挂念张力 `κ(t)`**：`κ0 · exp(-(t - t_onset) / τ_κ)`（闭合时置 `κ ← 0`），决定放电后是否重新蓄力回充。
- **竞选张力 `U(t)`**：放电前随挂念包络衰减，赢得聚光灯瞬间垂直放电 `U ← 0`，放电后按 `κ(t) · (1 - exp(-(t - t_fire) / τ_R))` 经不应期慢恢复。
- **无状态实时门槛 `Θ(t)`**：`min(Θ_max, U_floor + β · Σ P_j(t))`（默认 `u_floor=0.12, beta=0.20, theta_max=0.78, p_min=0.02`），随场上活跃余音总和自动水涨船高、静默退潮。

所有内核与扩展子系统严格遵守四条不变量（详述见 [01 号架构规范](docs/architecture/01-system-architecture.md)）：

- **INV-1 唯一总线与零越权**：跨子系统交互有且仅有只读不可变全局广播 `BroadcastPacket`。
- **INV-2 连续时间 `Δt` 与虚实同构**：核心与子系统禁止直读裸系统时钟（由 [test_static_rules.py](tests/test_static_rules.py) 强制校验）。
- **INV-3 按需快照与零固定轮询**：PSS（`Stage`）仅在信号精确越线时刻 `t_cross` 按需只读采样，无候选时完全休眠。
- **INV-4 机制先行与反补丁拟合**：严禁为迎合演示场景在容器层写入业务特判、硬编码定时器或任务挂起表。

---

## 系统组成：无意识容器 × 九大平权子系统 × 一脑多壳网关

| 模块 | 职责简述 | 机制文档 |
| --- | --- | --- |
| **`UnconsciousContainer`** | 单调物理时钟、`t_cross` 二分求解、原子点火、trace diff 与 `IDLE_SLEEP` 休眠 | [00 · 容器与阀门](docs/subsystems/00-container.md) |
| **`SensoryText / Vision / Audio`** | 三个独立平权的外部刺激感官入口（区分起跳脉冲与衰减余音） | [01 · 感官子系统](docs/subsystems/01-sensory.md) |
| **`MemorySubsystem v2`** | 结构化情景库、实体知识图谱、事件边界建构巩固、三态检索与 SQLite 归档 | [02 · 记忆子系统](docs/subsystems/02-memory.md) |
| **`ConsciousnessSubsystem`** | 起笔潜伏合流、流式状态机、中断续写、双层现实底座与 `<volition>` 刹车窗 | [03 · 意识流子系统](docs/subsystems/03-consciousness.md) |
| **`IntentionSubsystem`** | 分钟～小时级未竟任务、内生立项、进展伴随上台与线索点火 | [04 · 临时意图](docs/subsystems/04-intention.md) |
| **`DriveSubsystem`** | 周～月级底色驱力与静夜自然唤醒 | [05 · 长期倾向](docs/subsystems/05-drive.md) |
| **`ActionSubsystem`** | 仅认领 `VOLITION`、两阶段刹车守卫、多通道外显、动作副本与工具执行（时钟 / Gmail 只读） | [06 · 动作子系统](docs/subsystems/06-action.md) |
| **`ShellGateway`** | 零依赖本地双向 WebSocket 网关（`/ws/shell`），支撑一脑多壳与单档位唯一大脑锁 | [07 · 外壳网关](docs/subsystems/07-shell-gateway.md) |
| **`PolicySubsystem`** | 静默潜伏准则、权威防注入、刹车窗高优撞线拦截与踩坑避障经验 | [08 · 行为准则](docs/subsystems/08-policy.md) |

---

## 快速开始

MSub 运行时**零第三方依赖**，仅需 **Python 3.10+**。

### 安装（可选）

```bash
# 可编辑安装后可直接使用 `msub` 命令；不安装也可通过 `python scripts/lab.py` 或 `python -m msub` 启动
pip install -e .
```

### ① 本地认知观测实验台（`lab`，100% 离线零 CDN）

```bash
# 默认模式：确定性占位模板 + 自动选择记忆后端（无需联网或 API Key）
msub lab

# 接入 .env 中配置的真实 LLM 流式接口（及 Embedding 向量检索）
msub lab --backend llm

# 强制使用离线关键词记忆
msub lab --backend template --memory keyword
```

启动后打开 `http://127.0.0.1:8765`（独立轨道编辑器在 `/editor`），支持：
- **实时 / 回看双模**：倍速最高 `3600×` 与「跳至下一越线点」；底部时间轴与心智长卷可自由拖动回看（纯前端 `trace-mirror.js` 与 Python 内核误差 `≤ 2.22e-16`）。
- **观测视图**：2D 环形聚光灯舞台、动态 `U / P` 柱状图与 `Θ(t)` 构成堆叠柱、近 30s 滚动曲线。
- **内置与自定义轨道**：自带「问路打断」与「静夜长程倾向唤醒」轨道，支持 JSON 导入/导出与 `trace.jsonl` 下载。

### ② 日常桌面聊天与一脑多壳常驻（`chat` / `serve` / `shell`）

```bash
# 启动独立桌面聊天窗（默认作为 chat_desktop 外设壳自动附着已有大脑，否则托管启动）
msub chat

# 启动常驻大脑守护进程 + 本地 Shell Gateway（ws://127.0.0.1:8765/ws/shell）
msub serve -n main --backend llm --port 8765

# 接入常驻 QQ 外设壳（OneBot v11 / NapCatQQ；先在 data/envs/<档名>/.env 填入 MSUB_QQ_*）
msub serve -n main --backend llm --qq   # 单命令同进程启动
msub shell qq -n main                   # 或在独立终端热插拔接入

# 本地终端调试壳
msub shell cli
```

> 若未执行 `pip install -e .`，把上述 `msub` 替换为 `python scripts/lab.py`（桌面聊天也可直接用 `python scripts/chat.py`，QQ 壳可用 `python scripts/qq.py`）。

### ③ 存档环境管理（`env`，多档位隔离）

每个档位独立存储记忆、SQLite 归档、会话日志、自定义轨道、独立人格提示词与档位 `.env` 于 `data/envs/<name>/`（全局 Gmail OAuth 凭证共享 `data/gmail/`）。**`chat` / `serve` 默认使用激活档位（初始 `main`），`lab` 默认使用 `lab` 沙盒档**，互不污染：

```bash
msub env list                                      # 列出所有存档档位
msub env create work                               # 创建空白档
msub env create exp1 --clone main                  # 克隆记忆、轨道与 persona（不复制 bot token）
msub env activate work                             # 切换默认激活档位
msub env persona main --set "温和克制，说话简洁自然。" # 设置独立人格提示词（支持 --file / --clear）
msub env reset lab                                 # 清空记忆与会话（保留轨道与 .env）
msub env remove exp1                               # 删除档位
```

---

## `.env` 配置说明

参考 [.env.example](.env.example) 在仓库根目录创建 `.env`（已被 `.gitignore` 忽略），支持按优先级分层覆盖：`os.environ > data/envs/<name>/.env > 根目录 .env`。留空项自动降级为确定性占位模板与关键词记忆。

| 配置组 | 变量名 | 说明 |
| --- | --- | --- |
| **LLM 流式接口** | `MSUB_LLM_BASE_URL` / `MSUB_LLM_MODEL` / `MSUB_LLM_API_KEY` / `MSUB_LLM_TIMEOUT` | OpenAI 兼容流式对话接口 |
| **Embedding 向量** | `MSUB_EMBED_BASE_URL` / `MSUB_EMBED_MODEL` / `MSUB_EMBED_API_KEY` / `MSUB_EMBED_DIMENSIONS` / `MSUB_EMBED_TIMEOUT` | OpenAI 兼容向量接口（留空降级关键词检索） |
| **QQ 外设壳** | `MSUB_QQ_WS_URL` / `MSUB_QQ_TOKEN` / `MSUB_QQ_PRIMARY_USER` / `MSUB_QQ_ALLOWED_USERS` / `MSUB_QQ_ALLOWED_GROUPS` | OneBot v11 / NapCatQQ 正向 WebSocket |
| **Gmail 只读** | `MSUB_GMAIL_CREDENTIALS` / `MSUB_GMAIL_CLIENT_ID` / `MSUB_GMAIL_CLIENT_SECRET` / `MSUB_GMAIL_PROXY` | 可选 OAuth 2.0 桌面客户端配置 |

> 旧版 `M_AGENT_*` 环境变量前缀仍被完全兼容；同层级同时存在时优先读取 `MSUB_*`。

---

## 文档导航

- **正式架构规范**：[01 号架构规范：MSub 去中心化系统架构规范](docs/architecture/01-system-architecture.md)
- **子系统源码实测文档**：[子系统机制文档索引](docs/subsystems/README.md)
- **宣传片分镜剧本**：[《MSub：撤掉舞台之上的总导演》](docs/msub-promo-script.md)
- **理论PDF**：[极简主体认知理论（v1.0）](docs/reference/m-agent-theory-v1.pdf) · [P-U 动力学专题导读](docs/reference/p-u-dynamics-guide.pdf)
- **思想演进记录**：[阶段一：主体智能如何存在](docs/reference/stage-1.md) · [阶段二：主体连续性存在机制](docs/reference/stage-2.md) · [阶段三：责任主体与工作区记忆](docs/reference/stage-3.md) · [阶段四：理智是在舞台之上还是之中？](docs/reference/stage-4.md)
- **历史版本归档**：项目原名 `M-Agent`（始于对记忆与主体连续在场的探索），早期中心化责任主体实现存档于标签 `v0.4-subject-runtime`。

---

## 开发测试与校验

```bash
python -m compileall -q src
python -m pytest -q
node tests/js/test_mirror.js
node tests/js/test_track_model.js
node tests/js/smoke_lab_ui.js
python scripts/lab_smoke.py
```

## 许可

MIT，见 [LICENSE](LICENSE)。

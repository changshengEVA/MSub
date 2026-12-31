<div align="center">

<img alt="MSub — MindSubstrata" src="docs/assets/msub-hero.svg" width="100%" />

**承载连续心智的无意识基底与去中心化认知运行时**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-334155?style=flat-square&labelColor=1e293b&logo=python&logoColor=94a3b8)
![Zero Dependencies](https://img.shields.io/badge/Runtime%20Deps-0%20(Stdlib%20Only)-334155?style=flat-square&labelColor=1e293b)
![Continuous Time](https://img.shields.io/badge/Dynamics-Continuous%20%CE%94t-334155?style=flat-square&labelColor=1e293b)
![License MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square&labelColor=1e293b)

连续物理时间 `(P, U, κ, Θ)` · 无状态门槛点火 · 零固定轮询 · 一脑多壳（Desktop / QQ / Web Lab）

</div>

---

## 核心理念

主流拟人 Agent 往往依赖**表象补丁**：入口硬加 3 秒防抖等用户说完、被打断后维护显式任务挂起表、后台绑随机定时器逼模型没话找话。

**MSub（MindSubstrata）** 做了一次彻底的结构反转——**撤掉舞台正上方的“LLM 总导演”**，将当代自回归流式模型置于无意识容器内部，降格为与感官、记忆、意图、准则、倾向、动作**完全平权**的推理流子系统：

> **当代 LLM 真正缺失的不是推理或取舍能力，而是推理之外的整套无意识基底。**

正因为没有顶层调度器封死行为边界，MSub 也不是一套封闭的拟人脚本，而是一座**开放的心智动力学沙盒**：容器只立极简的连续物理时间 `Δt` 与 `(P, U, κ, Θ)` 信号契约——你可以自由拨动时间倍率与动力学参数、铺设跨昼夜环境轨道，也可以零侵入地接入全新的平权子系统（如生理节律、好奇驱力、情绪稳态、原生视听）与现实外壳，亲自观察并试探这套机制在长期演化中还会长出怎样未被预设的心智形态。

---

## 自然涌现

容器层不写业务 `if-else` 特判。以下并非写死的功能清单，而是连续时间场 `(P, U, κ, Θ)`（[dynamics.py](src/msub/core/dynamics.py)）运转时**首批被观测到的涌现样本**：

- **句中打断与退潮回接** —— 高张力感官脉冲刺穿实时门槛 `Θ(t)`，流式意识半句改口续写；交谈停歇、余音 `P(t)` 退潮后，台下慢充的未竟意图自动浮回心头。
- **`~1.0s` 刹车窗（Free Won't）** —— 外显意向 `<volition>` 需两次越线方才释放；脱口而出前若对方补话或潜伏准则（`PolicySubsystem`）高优撞线，原话当场撤回。
- **合法沉默与内在独白** —— 意识产出分流为 `<thought>`（内心默念，动作模块不认领）与 `<volition>`（外显言行），无需每条刺激都强行服务交付。
- **静夜关切与零轮询休眠** —— 微弱长程挂念 `κ(t)` 白天让位于日常忙碌，夜深 `Θ(t)` 退至底噪 `U_floor` 时自然越线唤醒记忆回声；无越线候选时 `0` 定时器、`0` 轮询彻底休眠（`IDLE_SLEEP`）。

---

## 快速开始

运行时**零第三方依赖**，仅需 **Python 3.10+**。

```bash
# 可选：注册 msub 命令（不安装也可直接用 python -m msub 或 python scripts/lab.py）
pip install -e .
```

### 1. 本地认知观测实验台（100% 离线零 CDN）

```bash
msub lab                  # 默认确定性模板模式（无需联网或 API Key，即开即玩）
msub lab --backend llm    # 接入 .env 中的真实流式 LLM 与向量记忆
```

打开 `http://127.0.0.1:8765`（轨道编辑器位于 `/editor`）：支持 2D 环形聚光灯舞台、实时 `U / P / Θ(t)` 动力学视图、最高 `3600×` 倍速、「跳至下一越线点」与误差 `≤ 2.22e-16` 的时间轴自由拖动回看。

### 2. 桌面聊天与一脑多壳常驻

通过零依赖本地双向网关 `ShellGateway`（`ws://127.0.0.1:8765/ws/shell`），桌面窗口、QQ 私聊/群聊与终端调试壳可同时挂载到同一颗常驻心智上：

```bash
msub chat                               # 启动独立桌面聊天窗（自动附着已有大脑或托管启动）
msub serve -n main --backend llm        # 启动常驻大脑守护进程与 Shell Gateway
msub serve -n main --backend llm --qq   # 同进程挂载 QQ 外设壳（OneBot v11 / NapCatQQ）
msub shell qq -n main                   # 或在独立终端热插拔接入 QQ 外设壳
```

### 3. 多档位隔离与独立人格（`env`）

各档位独立存储记忆、SQLite 归档、会话、轨道、人格 `persona.md` 与档位 `.env` 于 `data/envs/<name>/`（`chat` 默认用 `main` 档，`lab` 默认用 `lab` 沙盒档）：

```bash
msub env list
msub env create work
msub env create exp1 --clone main
msub env activate work
msub env persona main --set "温和克制，说话简洁自然。"
msub env reset lab
```

---

## 配置（`.env`）

参考 [.env.example](.env.example) 在根目录创建 `.env`（覆盖优先级：`os.environ > data/envs/<name>/.env > 根目录 .env`；留空自动降级离线模板与关键词检索，并向后兼容旧版 `M_AGENT_*` 前缀）：

- `MSUB_LLM_*` —— OpenAI 兼容流式对话接口（`BASE_URL` / `MODEL` / `API_KEY` / `TIMEOUT`）
- `MSUB_VLM_*` —— 可选多模态视觉接口（主 `LLM` 为 DeepSeek 等纯文本模型时提供视觉能力）
- `MSUB_EMBED_*` —— 可选向量检索接口（未配置时自动降级关键词记忆）
- `MSUB_QQ_*` —— 可选 OneBot v11 / NapCatQQ 正向 WebSocket 与白名单配置
- `MSUB_GMAIL_*` —— 可选只读 Gmail OAuth 2.0 凭证配置

---

## 架构与文档

- **顶层工程宪章**：[AGENTS.md（`INV-1 ~ INV-6`、第一性设计原则与工程红线）](AGENTS.md)
- **场域与七大子系统运转机制（`docs/mechanisms/`，[统合 PDF](docs/mechanisms/msub-mechanisms-spec.pdf)）**：
  - [00 · 认知动力场与全局舞台](docs/mechanisms/00-field.md)（统一标尺、`u_bu` + 模板共振、`(P, U, κ)` 演化、按块计载 `Θ(t)`、单一竞争广播与越线求解）
  - [01 · 感知（文本感官边缘）](docs/mechanisms/01-sensory.md) · [02 · 记忆（情景库与实体图谱）](docs/mechanisms/02-memory.md) · [03 · 语言推理流](docs/mechanisms/03-reasoning.md) · [04 · 临时意图](docs/mechanisms/04-intention.md) · [05 · 长期倾向](docs/mechanisms/05-drive.md) · [06 · 动作与结果核对](docs/mechanisms/06-action.md) · [07 · 行为准则与安全制动](docs/mechanisms/07-policy.md)
- **宣传片分镜剧本**：[《MSub：撤掉舞台之上的总导演》](docs/msub-promo-script.md)
- **历史研究记录（仅归档留存）**：`docs/reference/`（阶段演进与早期专题文档）
- **历史归档**：原名 `M-Agent`（始于对记忆与主体连续在场的探索），早期中心化版本存档于标签 `v0.4-subject-runtime`。

---

## 测试与许可

```bash
python -m pytest -q
node tests/js/test_mirror.js
node tests/js/test_track_model.js
node tests/js/smoke_lab_ui.js
python scripts/lab_smoke.py
```

MIT，见 [LICENSE](LICENSE)。

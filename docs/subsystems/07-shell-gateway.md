# 07 · 外壳网关（`ShellGateway`）

## 1. 定位与设计原则

`ShellGateway`（[hub.py](../../src/msub/gateway/hub.py)）基于零第三方依赖的 RFC 6455 标准库 WebSocket（[websocket.py](../../src/msub/gateway/websocket.py)）挂载在 `LabServer` 的 `/ws/shell` 路径上，支撑**「一个常驻大脑守护进程 + 多个去脑留体的平权外设壳」**：

- **零隐式调度与零时段禁言**：网关不维护“上次活跃通道”去替推理流猜路由，也不对静夜内生唤醒发往在线 IM 通道做时段拦截；它只把当前在线通道清单透明注入 `ContextPruner`，由推理流自主选择 `<volition channel="..." emotion="...">` 或 `<thought>` 沉默。
- **单档位唯一大脑锁（防双开踩档）**：每个存档目录由 `BrainInstanceLock`（[profiles.py](../../src/msub/profiles.py)）持有进程内 + OS 文件锁（`.brain.lock`）并发布实时端点 `.brain.json`；同一档位启动第二颗 `LabSession` 或在运行时执行 `env reset/remove` 会立即被 `ProfileInUseError` 阻止。
- **单机与多壳统一**：所有外设壳（包括本地桌面聊天窗 `chat_desktop`）均通过 `/ws/shell` 注册为平权在线通道，推理流在 `【当前在线外显通道】` 中同时看见所有在线端并自主选通道回复。
- **受阻诚实回流**：当有外部壳在线且推理流指定了离线通道（或在非本地对话广播下漏写 `channel`）时，网关绝不乱猜投递，而是调用 `ActionSubsystem.fail_speech_output` 并向 `TextSensorySubsystem` 回流一条 `stimulus_kind="system"` 的受阻反馈（带循环保护）。

## 2. 启动常驻守护进程与多壳共存

```bash
# 一键启动唯一大脑 + QQ 外设壳 + 桌面聊天窗壳 (chat_desktop)
python scripts/lab.py serve -n main --backend llm --qq --chat

# 推荐常驻方式：后台起唯一大脑，各外设壳独立热插拔
python scripts/lab.py serve -n main --backend llm
python scripts/qq.py -n main              # 自动从 .brain.json 发现网关端口
python scripts/chat.py -n main            # 若已有 serve 自动作为 chat_desktop 附着，否则自启唯一大脑
python scripts/lab.py shell chat -n main  # 强制纯外设壳模式附着（找不到则报错退出）
python scripts/lab.py shell cli           # 终端调试壳
```

默认暴露：
- Shell Gateway WebSocket：`ws://127.0.0.1:8765/ws/shell`
- 在线壳快照 HTTP：`GET http://127.0.0.1:8765/api/shells`
- 档位管理 HTTP：`GET/POST http://127.0.0.1:8765/api/profiles`
- 观测实验台 HTTP：`http://127.0.0.1:8765/`

## 3. 双向 JSON 帧协议

### 上行（外设壳 → 大脑）

| `type` | 关键字段 | 行为 |
| --- | --- | --- |
| `register` | `channel` + 可选 `description` **或** `channels: {channel_id: desc, ...}` **或** `sensors: {sensor_id: desc, ...}`（支持纯感知源注册，不进入 `online_channels`、不影响本地 `<volition>`）, 可选 `shell_id`, `modalities`, `streaming_output`, `channel_meta`（通道拓扑如 `scope: private/group`、`topology`）, `self_identity`（如 Bot 账号/昵称） | 注册在线外显通道与/或单向感知源，并汇总 `reality_state` 同步给 `ContextPruner` 与 `PolicySubsystem` |
| `sensory` | `text`, 可选 `modality` (`text`/`audio`/`vision`), `stimulus_kind` (`dialog`/`env`/`work`), `origin`, `u0`, `p0`, `tau_p_ms`, `percept_id`, `coalesce`, `emotion_hint`, `meta` | 按模态分发到对应的独立感官子系统；若目标通道有在途语音且为高显著打断输入，则同步下发 `interrupt_output` |
| `percept_activity` | `activity`（如 `speech_start`）, 可选 `origin` | 物理起音反射：不向舞台注入空文本包络，仅立即向该通道在途语音发送 `interrupt_output` |
| `output_status` | `output_id`, `status` (`playing`/`completed`/`interrupted`/`failed`), 可选 `spoken_text`, `channel`, `reason` | 维护、截断或失败回写 `ActionSubsystem` 中对应的 `EFFERENCE_COPY`；`status="failed"` 时保留真实失败目标通道（绝不误回落至 `cli.channel`）并向感官回流 `stimulus_kind="system"` 反馈 |
| `ping` | 可选 `req_id` | 返回 `pong` 与当前时钟 `now_ms` |

### 下行（大脑 → 外设壳）

| `type` | 关键字段 | 行为 |
| --- | --- | --- |
| `welcome` | `shell_id`, `session_id`, `profile_name`, `online_channels` | 连接建立后首帧推送 |
| `registered` | `ok`, `shell_id`, `channel`, `online_channels` | `register` 确认回执 |
| `channels_updated` | `online_channels` | 任意外壳上线或断开时广播 |
| `action_output` | `output_id`, `channel`, `text`, `emotion`, `focus_id`, `broadcast_id`, `timestamp_ms` | 推理流显式发往该通道的外显内容 |
| `interrupt_output` | `output_id`, `channel`, `reason`, `focus_id`, `timestamp_ms` | 因起音反射或流式打断通知外设壳停播当前语音 |
| `ack` | `ok`, 可选 `req_id`, `signal_id`, `output_id`, `error` | 上行指令回执 |

## 4. 已内置外设壳（`src/msub/shells/`）

### 本地桌面聊天窗壳（`chat_desktop`）

- 源码：[app.py](../../src/msub/chat/app.py) · [bridge.py](../../src/msub/chat/bridge.py) · [chat.html](../../src/msub/chat/chat.html)。
- 注册为 `chat_desktop`（`scope="private"`、`platform="desktop"`、`sender_role="owner"`），支持自动探测 `.brain.json` 附着已有 `serve` 大脑（关闭窗口不影响后台大脑和 QQ）或在无大脑时自启唯一大脑并挂载自己。
- 按通道隔离气泡：主对话流仅显示 `chat_desktop` 的收发气泡，跨通道消息（`im_qq`、`im_qq_g...`）折叠进「内心」视图（`[外部·...]` / `[环境·...]` / `[发往·...]`）。

### QQ 外设壳（OneBot v11 / NapCatQQ 正向 WebSocket）

- 源码：[base.py](../../src/msub/shells/base.py)（断线自动重连客户端）、[qq_onebot.py](../../src/msub/shells/qq_onebot.py)（QQ 桥接器）、[cli_shell.py](../../src/msub/shells/cli_shell.py)（终端调试壳）。
- 零提示词、零记忆、零人工防抖延迟：收到消息即刻投递至 `/ws/shell`，连发碎消息依靠内核流式中断自然融合。
- 通道映射：主人私聊绑定 `im_qq`（启动即在线，支持主动/半夜发私聊），额外白名单好友绑定 `im_qq_u<uid>`，白名单群绑定 `im_qq_g<gid>`（`@` 为 `dialog / u0=0.85`，非 `@` 为 `env / u0=0.58`）。
- 跨通道主人同一性与源监控：上报 `channel_meta` 与 `self_identity`；正文不再拼接 `[昵称]` 前缀，而是在 `meta` 中结构化传递 `sender_name`、`sender_id`、`sender_role`（群内 `user_id == primary_user` 仍标为 `owner`）、`channel_scope`、`mentioned_self`、`has_media`；发送失败/异常时携带 `output_id` 回报 `output_status(status="failed", channel=..., reason=...)`，成功时回报 `completed`。
- 配置文件分层：`环境变量 > data/envs/<档名>/.env > 根目录 .env`。

```bash
# 方式一：单命令启动常驻大脑 + QQ 外设壳
python scripts/lab.py serve -n main --backend llm --qq

# 方式二：分进程独立热插拔（推荐 24h 常驻）
python scripts/lab.py serve -n main --backend llm
python scripts/qq.py -n main
```

### Gmail 实时感知外设壳（`mail_gmail`）

- 源码：[gmail_shell.py](../../src/msub/shells/gmail_shell.py) · 启动脚本：[mail.py](../../scripts/mail.py)。
- 以纯感知源（`channels={}`, `sensors={"mail_gmail": ...}`）注册到 `/ws/shell`：平时大脑保持 `0` 轮询 `IDLE_SLEEP`，仅通过 Gmail REST `history.list` 增量游标捕获新邮件到达边缘。
- 四道防爆机制：冷启动高水位基线化（`cursor.json`）、离线积压/突发洪峰单包 Digest 折叠与 `percept_id` 原地融合、围绕 `Θ_max=0.78` 的物理显著度分级（VIP / 已读或已回线程 / 直接回信 `u0=0.80`，普通邮件 `u0=0.62`，促销订阅默认过滤）、`seen_ids` 去重环与每分钟脉冲限流。

```bash
python scripts/lab.py serve -n main --backend llm --mail   # 同进程挂载邮件感知壳
python scripts/mail.py -n main                           # 或独立终端热插拔接入
```

## 5. 代码索引

- WebSocket 协议层：[websocket.py](../../src/msub/gateway/websocket.py)（含 `ws_connect` / `ws_connect_url` 轻量客户端）
- 网关核心：[hub.py](../../src/msub/gateway/hub.py)
- 外设壳测试：[test_shell_gateway.py](../../tests/test_shell_gateway.py) · [test_qq_shell.py](../../tests/test_qq_shell.py)

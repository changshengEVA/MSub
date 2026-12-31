"""Command-line entry point for MSub."""
from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
import webbrowser

from msub.adapters import GmailError, LabConfig, MailShellConfig, QQShellConfig
from msub.chat import DEFAULT_CHAT_CHANNEL, run_desktop_chat
from msub.diagnostics import (
    format_duration,
    format_sim_time,
    format_wall_time,
    list_diagnostic_sources,
    load_trace_jsonl,
    resolve_clip_window,
    save_clip_bundle,
    slice_to_track,
    slice_trace,
)
from msub.lab import LabServer, LabSession
from msub.lab.tracks import save_user_track
from msub.profiles import ProfileInUseError, ProfileManager, discover_running_brain
from msub.shells import CliShell, GmailShell, OneBotQQShell


def _pick_env_arg(args: argparse.Namespace) -> str:
    val = getattr(args, "name", None) or getattr(args, "env_name", None)
    return str(val or "").strip()


def _print_env_list(pm: ProfileManager) -> None:
    items = pm.list_envs()
    print(f"存档根目录：{pm.envs_dir}")
    print("# 标记 * 为 chat 默认激活档位（lab 默认使用 lab 沙盒档）")
    for info in items:
        mark = "*" if info.active else " "
        extra = f"  [{info.description}]" if info.description else ""
        persona_flag = "有" if info.has_persona else "-"
        print(
            f"{mark} {info.name:<16}  记忆={info.memory_count:<4}  归档={info.archive_count:<4}  "
            f"会话={info.session_count:<4}  人格={persona_flag:<2}  {info.path}{extra}"
        )


def _handle_env_command(args: argparse.Namespace) -> int:
    pm = ProfileManager(args.data_root)
    action = getattr(args, "env_action", None) or "list"
    try:
        if action in ("list", "ls"):
            _print_env_list(pm)
            return 0

        if action == "create":
            name = _pick_env_arg(args)
            if not name:
                print("错误：请指定要创建的档位名称（例如：env create work）", file=sys.stderr)
                return 2
            info = pm.create_env(name, clone_from=args.clone, description=args.desc or "")
            if args.activate:
                info = pm.set_active_env(info.name)
            suffix = "（已设为激活档位）" if info.active else ""
            cloned = f"（克隆自 {info.cloned_from}）" if info.cloned_from else ""
            print(f"已创建档位：{info.name}{cloned}{suffix} -> {info.path}")
            return 0

        if action in ("activate", "use"):
            name = _pick_env_arg(args)
            if not name:
                print("错误：请指定要激活的档位名称（例如：env activate work）", file=sys.stderr)
                return 2
            info = pm.set_active_env(name)
            print(f"已切换默认激活档位：{info.name} -> {info.path}")
            return 0

        if action in ("remove", "rm", "delete"):
            name = _pick_env_arg(args)
            if not name:
                print("错误：请指定要删除的档位名称（例如：env remove exp1）", file=sys.stderr)
                return 2
            removed = pm.remove_env(name)
            if not removed:
                print(f"未找到档位：{name}", file=sys.stderr)
                return 1
            print(f"已删除档位：{name}（当前激活档位：{pm.get_active_env()}）")
            return 0

        if action in ("reset", "clear"):
            name = _pick_env_arg(args)
            if not name:
                print("错误：请指定要清空的档位名称（例如：env reset lab）", file=sys.stderr)
                return 2
            info = pm.reset_env(name)
            print(f"已清空档位记忆与会话：{info.name}（保留自定义轨道与 env.json）")
            return 0

        if action == "info":
            name = _pick_env_arg(args) or pm.get_active_env()
            pm.ensure_default_envs()
            info = pm.get_env_info(name, _active_name=pm.get_active_env())
            print(f"名称：    {info.name}{' *' if info.active else ''}")
            print(f"路径：    {info.path}")
            print(f"描述：    {info.description or '-'}")
            print(f"创建时间：{info.created_at or '-'}")
            print(f"克隆来源：{info.cloned_from or '-'}")
            print(f"记忆条数：{info.memory_count}")
            print(f"归档条数：{info.archive_count}")
            print(f"会话记录：{info.session_count}")
            p_path = pm.persona_path(name)
            if info.has_persona:
                print(f"人格设定：已配置 ({p_path})")
            else:
                print("人格设定：未配置（默认中性）")
            env_file = pm.dotenv_path(name)
            if info.has_dotenv:
                print(f"档位配置：已配置覆盖 ({env_file})")
            else:
                print(f"档位配置：继承根目录 .env ({env_file})")
            return 0

        if action == "persona":
            mutating = sum(
                1 for flag in (args.set_text is not None, args.file_path is not None, bool(args.clear)) if flag
            )
            if mutating > 1:
                print("错误：--set、--file、--clear 不能同时使用", file=sys.stderr)
                return 2
            pm.ensure_default_envs()
            name = _pick_env_arg(args) or pm.get_active_env()
            if args.clear:
                removed = pm.clear_persona(name)
                print(f"已清空档位 [{name}] 的人格提示词" if removed else f"档位 [{name}] 当前未设置人格提示词")
                return 0
            if args.file_path is not None:
                src = Path(args.file_path)
                if not src.is_file():
                    print(f"错误：找不到文件 {src}", file=sys.stderr)
                    return 1
                content = src.read_text(encoding="utf-8-sig")
                target = pm.set_persona(name, content)
                print(f"已导入人格提示词到档位 [{name}]：{target}")
                return 0
            if args.set_text is not None:
                target = pm.set_persona(name, args.set_text)
                if args.set_text.strip():
                    print(f"已写入档位 [{name}] 的人格提示词：{target}")
                else:
                    print(f"已清空档位 [{name}] 的人格提示词")
                return 0
            text = pm.get_persona(name)
            target = pm.persona_path(name)
            print(f"档位：{name}  文件：{target}")
            if text:
                print("-" * 40)
                print(text)
            else:
                print("（当前未设置独立人格提示词，使用默认中性推理流；可直接编辑该路径或用 --set / --file 设置）")
            return 0

        print(f"未知 env 子命令：{action}", file=sys.stderr)
        return 2
    except (ValueError, FileExistsError, FileNotFoundError, ProfileInUseError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


def _resolve_cli_vision(
    args: argparse.Namespace,
    cfg: LabConfig,
    *,
    always_enabled: bool = False,
) -> tuple[bool, str, str | None]:
    """Resolve single active visual screen config ('screen' desktop or 'camera' monitor)."""
    from msub.vision import normalize_vision_source

    flag_camera = bool(getattr(args, "camera", False))
    explicit_source = getattr(args, "vision_source", None)
    if flag_camera and explicit_source is not None:
        norm_explicit = normalize_vision_source(explicit_source)
        if norm_explicit != "camera":
            raise ValueError(
                "--camera 与 --vision-source screen 不能同时指定（同一时刻只挂载一块视觉屏幕）。"
            )
    enabled = True if always_enabled else bool(
        getattr(args, "vision", False) or flag_camera or explicit_source is not None
    )
    if flag_camera:
        source = "camera"
    elif explicit_source is not None:
        source = normalize_vision_source(explicit_source)
    else:
        source = normalize_vision_source(cfg.vision.source)

    raw_dev = getattr(args, "camera_device", None)
    if raw_dev is not None and str(raw_dev).strip() != "":
        cam_dev: str | None = str(raw_dev).strip()
    elif cfg.vision.camera_device:
        cam_dev = cfg.vision.camera_device
    else:
        cam_dev = None
    return enabled, source, cam_dev


def _print_camera_devices() -> int:
    from msub.vision import list_camera_devices

    devices = list_camera_devices()
    if not devices:
        print("未检测到可用的摄像头设备。")
        return 0
    print(f"检测到 {len(devices)} 个摄像头设备（默认 auto 优先选择物理摄像头）：")
    for dev in devices:
        kind = "虚拟" if dev.is_virtual else "物理"
        print(f"  [{dev.index}] {dev.name}  [{kind}]")
    return 0


async def _run_lab(args: argparse.Namespace) -> int:
    pm: ProfileManager | None = None
    if args.data_dir:
        cfg = LabConfig.load(args.env, profile_dir=args.data_dir)
        backend_choice = args.backend
        if backend_choice == "auto":
            backend_choice = "llm" if cfg.llm is not None else "template"
        session = await LabSession.create(
            cfg,
            backend=backend_choice,
            memory=args.memory,
            data_dir=args.data_dir,
            env_path=args.env,
            auto_backend=(args.backend == "auto"),
        )
        profile_line = f"  数据目录：  {args.data_dir}\n"
    else:
        pm = ProfileManager(args.data_root)
        info = pm.resolve_for_lab(args.env_name)
        cfg = LabConfig.load(args.env, profile_dir=info.path)
        backend_choice = args.backend
        if backend_choice == "auto":
            backend_choice = "llm" if cfg.llm is not None else "template"
        session = await LabSession.create(
            cfg,
            backend=backend_choice,
            memory=args.memory,
            data_dir=info.path,
            profile_name=info.name,
            shared_gmail_dir=pm.shared_gmail_dir,
            env_path=args.env,
            auto_backend=(args.backend == "auto"),
        )
        profile_line = f"  存档环境：  {info.name} ({info.path})\n"
    vis_enabled, vis_source, vis_cam_dev = _resolve_cli_vision(args, cfg)
    server = LabServer(session, host=args.host, port=args.port, profile_manager=pm)
    await server.start()
    url = f"http://{args.host}:{server.bound_port}"
    ws_url = f"ws://{args.host}:{server.bound_port}/ws/shell"
    vision_ctrl = None
    vision_task: asyncio.Task[None] | None = None
    if vis_enabled:
        from msub.vision import build_vision_controller

        vision_ctrl = build_vision_controller(
            session,
            cfg,
            source=vis_source,
            camera_device=vis_cam_dev,
            enable_hud=not bool(getattr(args, "no_hud", False)),
            sample_interval_ms=int(getattr(args, "vision_interval_ms", 250)),
        )
        vision_task = asyncio.create_task(vision_ctrl.run())
    print(f"MSub 实验台已启动：{url}", flush=True)
    vis_label = "摄像头监视器" if vis_source == "camera" else "桌面视觉"
    hud_label = "无窗口" if getattr(args, "no_hud", False) else ("小窗开启" if vis_source == "camera" else "开启")
    vision_line = (
        f"\n  {vis_label}：开启（HUD={hud_label}，"
        f"间隔={getattr(args, 'vision_interval_ms', 250)}ms）"
        if vision_ctrl is not None
        else ""
    )
    print(
        f"  外壳网关：  {ws_url}\n"
        f"{profile_line}"
        f"  推理流后端：{session.state_snapshot()['backend_label']}\n"
        f"  记忆后端：  {session.state_snapshot()['memory_label']}"
        f"{vision_line}",
        flush=True,
    )
    try:
        await server.serve_forever()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if vision_ctrl is not None:
            vision_ctrl.stop()
        if vision_task is not None:
            vision_task.cancel()
            await asyncio.gather(vision_task, return_exceptions=True)
        await server.close()
    return 0


async def _run_vision(args: argparse.Namespace) -> int:
    from msub.vision import build_vision_controller

    if getattr(args, "list_cameras", False):
        return _print_camera_devices()

    pm = ProfileManager(args.data_root)
    info = pm.resolve_for_chat(args.env_name)
    cfg = LabConfig.load(args.env, profile_dir=info.path)
    _, vis_source, vis_cam_dev = _resolve_cli_vision(args, cfg, always_enabled=True)
    backend_choice = args.backend
    if backend_choice == "auto":
        backend_choice = "llm" if cfg.llm is not None else "template"
    session = await LabSession.create(
        cfg,
        backend=backend_choice,
        memory=args.memory,
        data_dir=info.path,
        env_random=False,
        seed_default_drive=False,
        profile_name=info.name,
        shared_gmail_dir=pm.shared_gmail_dir,
        env_path=args.env,
    )
    if vis_source == "camera":
        sensor_id = "vision_camera"
        sensor_desc = "摄像头实时画面监视器屏幕"
        channel_desc = "摄像头监视器视觉通道"
    else:
        sensor_id = "vision_desktop"
        sensor_desc = "双分辨率屏幕视觉"
        channel_desc = "桌面视觉监视通道"
    session.set_available_channels(
        {sensor_id: channel_desc},
        reality_state={"modalities": ["text", "vision"], "sensors": {sensor_id: sensor_desc}},
    )
    ctrl = build_vision_controller(
        session,
        cfg,
        source=vis_source,
        camera_device=vis_cam_dev,
        enable_hud=not bool(args.no_hud),
        sample_interval_ms=args.interval_ms,
    )
    src_label = "摄像头监视器" if vis_source == "camera" else "桌面屏幕"
    hud_label = "无窗口" if args.no_hud else ("小窗开启" if vis_source == "camera" else "开启")
    print(
        f"MSub 视觉监视器已启动（源={src_label}，档位={info.name}，HUD={hud_label}，"
        f"间隔={args.interval_ms}ms）",
        flush=True,
    )
    try:
        await ctrl.run(duration_s=args.duration)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        ctrl.stop()
        session.close()
    return 0


async def _run_serve(args: argparse.Namespace) -> int:
    pm: ProfileManager | None = None
    if args.data_dir:
        cfg = LabConfig.load(args.env, profile_dir=args.data_dir)
        backend_choice = args.backend
        if backend_choice == "auto":
            backend_choice = "llm" if cfg.llm is not None else "template"
        session = await LabSession.create(
            cfg,
            backend=backend_choice,
            memory=args.memory,
            data_dir=args.data_dir,
            env_random=args.random_env,
            seed_default_drive=False,
            env_path=args.env,
            auto_backend=(args.backend == "auto"),
        )
        profile_line = f"  数据目录：  {args.data_dir}\n"
    else:
        pm = ProfileManager(args.data_root)
        info = pm.resolve_for_chat(args.env_name)
        cfg = LabConfig.load(args.env, profile_dir=info.path)
        backend_choice = args.backend
        if backend_choice == "auto":
            backend_choice = "llm" if cfg.llm is not None else "template"
        session = await LabSession.create(
            cfg,
            backend=backend_choice,
            memory=args.memory,
            data_dir=info.path,
            env_random=args.random_env,
            seed_default_drive=False,
            profile_name=info.name,
            shared_gmail_dir=pm.shared_gmail_dir,
            fallback_persona_root=pm.root_dir,
            env_path=args.env,
            auto_backend=(args.backend == "auto"),
        )
        profile_line = f"  存档环境：  {info.name} ({info.path})\n"
    server = LabServer(session, host=args.host, port=args.port, profile_manager=pm)
    await server.start()
    url = f"http://{args.host}:{server.bound_port}"
    ws_url = f"ws://{args.host}:{server.bound_port}/ws/shell"
    print(f"MSub 常驻大脑守护进程已启动", flush=True)
    print(
        f"  Shell Gateway: {ws_url}\n"
        f"  观测实验台：   {url}\n"
        f"{profile_line}"
        f"  推理流后端：   {session.state_snapshot()['backend_label']}\n"
        f"  记忆后端：     {session.state_snapshot()['memory_label']}",
        flush=True,
    )
    qq_task: asyncio.Task[None] | None = None
    qq_shell: OneBotQQShell | None = None
    if getattr(args, "qq", False):
        qcfg = cfg.qq
        qq_cfg = QQShellConfig(
            ws_url=qcfg.ws_url,
            token=qcfg.token,
            primary_user=qcfg.primary_user,
            allowed_users=qcfg.allowed_users,
            allowed_groups=qcfg.allowed_groups,
            gateway_url=ws_url,
            channel=qcfg.channel,
        )
        qq_shell = OneBotQQShell(qq_cfg)
        print(
            f"  QQ 外设壳：    {qq_cfg.ws_url}（主通道 {qq_cfg.channel}"
            f"{'，主人 ' + qq_cfg.primary_user if qq_cfg.primary_user else ''}）",
            flush=True,
        )
        qq_task = asyncio.create_task(qq_shell.run_forever())
    mail_task: asyncio.Task[None] | None = None
    mail_shell: GmailShell | None = None
    if getattr(args, "mail", False):
        mail_data_dir = Path(args.data_dir) if args.data_dir else info.path
        mail_shared_dir = None if args.data_dir else pm.shared_gmail_dir  # type: ignore[union-attr]
        mail_cfg = replace(cfg.mail, gateway_url=ws_url)
        mail_shell = GmailShell(
            cfg,
            mail_config=mail_cfg,
            data_dir=mail_data_dir,
            shared_gmail_dir=mail_shared_dir,
        )
        print(
            f"  邮件感知壳：   {mail_cfg.sensor_id}"
            f"（间隔 {mail_cfg.poll_interval_s:g}s–{mail_cfg.idle_max_interval_s:g}s，"
            f"发送={'开启' if mail_cfg.allow_send else '仅草稿'}）",
            flush=True,
        )
        mail_task = asyncio.create_task(mail_shell.run_forever())
    vision_ctrl = None
    vision_task: asyncio.Task[None] | None = None
    vis_enabled, vis_source, vis_cam_dev = _resolve_cli_vision(args, cfg)
    if vis_enabled:
        from msub.vision import build_vision_controller

        vision_ctrl = build_vision_controller(
            session,
            cfg,
            source=vis_source,
            camera_device=vis_cam_dev,
            enable_hud=not bool(getattr(args, "no_hud", False)),
            sample_interval_ms=int(getattr(args, "vision_interval_ms", 250)),
        )
        vis_label = "摄像头监视器" if vis_source == "camera" else "桌面视觉"
        hud_label = "无窗口" if getattr(args, "no_hud", False) else ("小窗开启" if vis_source == "camera" else "开启")
        print(
            f"  {vis_label}：   开启（HUD={hud_label}，"
            f"间隔={getattr(args, 'vision_interval_ms', 250)}ms）",
            flush=True,
        )
        vision_task = asyncio.create_task(vision_ctrl.run())
    try:
        await server.serve_forever()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if vision_ctrl is not None:
            vision_ctrl.stop()
        if vision_task is not None:
            vision_task.cancel()
            await asyncio.gather(vision_task, return_exceptions=True)
        if mail_shell is not None:
            mail_shell.stop()
        if mail_task is not None:
            mail_task.cancel()
            await asyncio.gather(mail_task, return_exceptions=True)
        if qq_shell is not None:
            qq_shell.stop()
        if qq_task is not None:
            qq_task.cancel()
            await asyncio.gather(qq_task, return_exceptions=True)
        await server.close()
    return 0


async def _run_shell_qq(args: argparse.Namespace) -> int:
    if args.data_dir:
        target_dir = Path(args.data_dir)
        cfg = LabConfig.load(args.env, profile_dir=target_dir)
        profile_label = str(target_dir)
    else:
        pm = ProfileManager(args.data_root)
        info = pm.resolve_for_chat(args.env_name)
        target_dir = info.path
        cfg = LabConfig.load(args.env, profile_dir=target_dir)
        profile_label = f"{info.name} ({target_dir})"

    base = cfg.qq
    ws_url = str(args.ws_url or base.ws_url).strip()
    token = str(args.token if args.token is not None else base.token).strip()
    primary = str(args.primary_user if args.primary_user is not None else base.primary_user).strip()
    if args.gateway:
        gw_url = str(args.gateway).strip()
    else:
        found = discover_running_brain(target_dir)
        gw_url = str(found["gateway_url"]) if found is not None else str(base.gateway_url).strip()
    channel = str(args.channel or base.channel).strip().lower() or "im_qq"
    users = list(base.allowed_users)
    if primary and primary not in users:
        users.insert(0, primary)

    qq_cfg = QQShellConfig(
        ws_url=ws_url,
        token=token,
        primary_user=primary,
        allowed_users=tuple(users),
        allowed_groups=base.allowed_groups,
        gateway_url=gw_url,
        channel=channel,
    )
    shell = OneBotQQShell(qq_cfg, allow_any_private=bool(args.allow_any_private))
    print(
        f"MSub QQ 外设壳已启动\n"
        f"  存档配置：  {profile_label}\n"
        f"  OneBot WS：{qq_cfg.ws_url}\n"
        f"  大脑网关：  {qq_cfg.gateway_url}\n"
        f"  主通道：    {qq_cfg.channel}（主人={qq_cfg.primary_user or '未设'}，"
        f"群白名单={len(qq_cfg.allowed_groups)}）",
        flush=True,
    )
    try:
        await shell.run_forever()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await shell.close()
    return 0


async def _run_shell_mail(args: argparse.Namespace) -> int:
    shared_gmail_dir: Path | None = None
    if args.data_dir:
        target_dir = Path(args.data_dir)
        cfg = LabConfig.load(args.env, profile_dir=target_dir)
        profile_label = str(target_dir)
    else:
        pm = ProfileManager(args.data_root)
        info = pm.resolve_for_chat(args.env_name)
        target_dir = info.path
        shared_gmail_dir = pm.shared_gmail_dir
        cfg = LabConfig.load(args.env, profile_dir=target_dir)
        profile_label = f"{info.name} ({target_dir})"

    base = cfg.mail
    if args.gateway:
        gw_url = str(args.gateway).strip()
    else:
        found = discover_running_brain(target_dir)
        gw_url = str(found["gateway_url"]) if found is not None else str(base.gateway_url).strip()

    sensor_id = str(args.sensor_id or base.sensor_id).strip().lower() or "mail_gmail"
    poll_s = base.poll_interval_s if args.poll_interval is None else max(5.0, min(3600.0, float(args.poll_interval)))
    idle_max_s = max(poll_s, base.idle_max_interval_s)
    vip_senders = base.vip_senders
    if args.vip_senders is not None:
        import re as _re

        vip_senders = tuple(
            tok.strip().lower()
            for tok in _re.split(r"[\s,，]+", str(args.vip_senders).strip())
            if tok.strip()
        )
    ignore_promotions = False if args.include_promotions else base.ignore_promotions
    startup_summary = False if args.no_startup_summary else base.startup_summary

    mail_cfg = MailShellConfig(
        poll_interval_s=poll_s,
        idle_max_interval_s=idle_max_s,
        sensor_id=sensor_id,
        gateway_url=gw_url,
        vip_senders=vip_senders,
        ignore_promotions=ignore_promotions,
        startup_summary=startup_summary,
        max_individual_burst=base.max_individual_burst,
        max_pulses_per_min=base.max_pulses_per_min,
        allow_send=base.allow_send,
    )
    shell = GmailShell(
        cfg,
        mail_config=mail_cfg,
        data_dir=target_dir,
        shared_gmail_dir=shared_gmail_dir,
    )
    print(
        f"MSub Gmail 实时感知外设壳已启动\n"
        f"  存档配置：  {profile_label}\n"
        f"  大脑网关：  {mail_cfg.gateway_url}\n"
        f"  感知源ID：  {mail_cfg.sensor_id}（轮询 {mail_cfg.poll_interval_s:g}s–{mail_cfg.idle_max_interval_s:g}s，"
        f"过滤推广={'是' if mail_cfg.ignore_promotions else '否'}）\n"
        f"  游标文件：  {shell.cursor_path}",
        flush=True,
    )
    try:
        await shell.run_forever()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await shell.close()
    return 0


async def _run_shell_cli(args: argparse.Namespace) -> int:
    shell = CliShell(
        args.gateway,
        channel=args.channel,
        description=args.desc,
    )
    try:
        await shell.run_forever()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    return 0


def _resolve_diag_target(args: argparse.Namespace) -> tuple[Path, str]:
    if getattr(args, "data_dir", None):
        target = Path(args.data_dir)
        return target, target.name
    pm = ProfileManager(args.data_root)
    info = pm.resolve_for_chat(args.env_name)
    return info.path, info.name


def _handle_trace_list(args: argparse.Namespace) -> int:
    target_dir, label = _resolve_diag_target(args)
    sources = list_diagnostic_sources(target_dir)
    print(f"诊断数据目录：{label} ({target_dir})")
    print("=== 会话流水 (sessions) ===")
    if not sources["sessions"]:
        print("  （暂无会话记录）")
    else:
        for s in sources["sessions"]:
            wall = (
                f"{format_wall_time(s['wall_start_ms'])} ~ {format_wall_time(s['wall_end_ms'], with_date=False)}"
                if s.get("wall_start_ms") is not None
                else "无墙钟"
            )
            diag_flag = "白盒" if s.get("has_diag") else "基础"
            print(
                f"  {s['id']:<14}  记录={s['record_count']:<5}  广播={s['broadcast_count']:<4}  "
                f"时长={format_duration(s['duration_ms']):<8}  [{diag_flag}]  {wall}"
            )
    print("=== 已保存切片 (clips) ===")
    if not sources["clips"]:
        print("  （暂无诊断切片）")
    else:
        for c in sources["clips"]:
            anom = c.get("anomaly_count", "-")
            print(
                f"  {c['id']:<28}  记录={c['record_count']:<5}  广播={c['broadcast_count']:<4}  "
                f"异常={anom:<3}  时长={format_duration(c['duration_ms'])}"
            )
    return 0


def _handle_trace_clip(args: argparse.Namespace) -> int:
    target_dir, prof_label = _resolve_diag_target(args)
    explicit_file = getattr(args, "file", None)
    session_id = ""
    if explicit_file:
        src_path = Path(explicit_file)
        if not src_path.is_file():
            print(f"错误：找不到 trace 文件 {src_path}", file=sys.stderr)
            return 1
        session_id = src_path.stem
    else:
        sources = list_diagnostic_sources(target_dir)
        sessions = sources["sessions"]
        if not sessions:
            print(f"错误：目录 {target_dir / 'sessions'} 下没有可截取的会话 .jsonl 文件", file=sys.stderr)
            return 1
        req_sid = str(getattr(args, "session", None) or "latest").strip()
        picked = None
        if req_sid.lower() == "latest":
            picked = sessions[0]
        else:
            for item in sessions:
                if item["id"] == req_sid or item["id"].startswith(req_sid):
                    picked = item
                    break
        if picked is None:
            print(f"错误：未找到会话 '{req_sid}'（可用 msub trace list 查看）", file=sys.stderr)
            return 1
        src_path = Path(picked["path"])
        session_id = str(picked["id"])

    records = load_trace_jsonl(src_path)
    if not records:
        print(f"错误：trace 文件为空：{src_path}", file=sys.stderr)
        return 1

    if getattr(args, "clip_all", False):
        times = [r.timestamp_ms for r in records]
        start_ms, end_ms = min(times), max(times)
    else:
        start_ms, end_ms = resolve_clip_window(
            records,
            start_spec=getattr(args, "from_spec", None),
            end_spec=getattr(args, "to_spec", None),
            last_spec=getattr(args, "last", None),
            wall_start_spec=getattr(args, "wall_from", None),
            wall_end_spec=getattr(args, "wall_to", None),
            default_last_ms=300_000,
        )

    out_arg = getattr(args, "out", None)
    if out_arg:
        out_dir = Path(out_arg)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        sid6 = (session_id or "trace")[:6]
        out_dir = target_dir / "clips" / f"clip-{stamp}-{sid6}"

    manifest = save_clip_bundle(
        records,
        out_dir,
        start_ms=start_ms,
        end_ms=end_ms,
        session_id=session_id,
        profile_name=prof_label,
    )

    saved_track_id: str | None = None
    save_track_arg = getattr(args, "save_track", None)
    if save_track_arg is not None:
        clip = slice_trace(records, start_ms, end_ms, session_id=session_id, profile_name=prof_label)
        track_obj = slice_to_track(clip)
        raw_tid = None if save_track_arg == "auto" else str(save_track_arg).strip()
        saved_track_id = save_user_track(target_dir / "tracks", raw_tid, track_obj)

    print(f"已生成诊断切片：{manifest['clip_id']}")
    print(
        f"  来源会话：  {session_id} ({src_path})\n"
        f"  模拟时间窗：{format_sim_time(manifest['start_ms'])} ~ {format_sim_time(manifest['end_ms'])}"
        f"（{format_duration(manifest['duration_ms'])}）"
    )
    if manifest.get("wall_start_ms") is not None:
        print(
            f"  真实时间窗：{format_wall_time(manifest['wall_start_ms'])} ~ "
            f"{format_wall_time(manifest['wall_end_ms'], with_date=False)}"
        )
    print(
        f"  统计：      记录={manifest['record_count']}  基线={manifest['baseline_count']}  "
        f"广播={manifest['broadcast_count']}  异常线索={manifest['anomaly_count']}"
    )
    for k, fpath in manifest["files"].items():
        print(f"  {k:<12}: {fpath}")
    if saved_track_id is not None:
        print(f"  repro_track : 已写入实验轨道库 -> {saved_track_id}")

    if getattr(args, "open_report", False):
        html_path = Path(manifest["files"]["report_html"]).resolve()
        webbrowser.open(html_path.as_uri())
    return 0


def _add_clip_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("-n", "--env-name", default=None, help="目标存档环境名（默认当前 activate 档）")
    p.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")
    p.add_argument("-s", "--session", default="latest", help="会话 ID 或前缀（默认 latest 最新会话）")
    p.add_argument("-f", "--file", default=None, help="显式指定任意 .jsonl trace 文件路径")
    p.add_argument("--last", default=None, help="截取末尾时长（如 90s、3m、15m、1h；无其他范围参数时默认 5m）")
    p.add_argument("--all", dest="clip_all", action="store_true", help="截取整场会话")
    p.add_argument("--from", dest="from_spec", default=None, help="模拟起点时间（ms 整数、+30s、HH:MM:SS、Day N HH:MM:SS）")
    p.add_argument("--to", dest="to_spec", default=None, help="模拟终点时间")
    p.add_argument("--wall-from", default=None, help="真实挂钟起点时间（如 11:35 或 2026-12-29 11:35:00）")
    p.add_argument("--wall-to", default=None, help="真实挂钟终点时间")
    p.add_argument("-o", "--out", default=None, help="输出切片目录（默认 <env>/clips/clip-时间戳-sid）")
    p.add_argument(
        "--save-track",
        nargs="?",
        const="auto",
        default=None,
        help="同时将外部输入保存为实验台可复现轨道（可选指定轨道 ID）",
    )
    p.add_argument("--open", dest="open_report", action="store_true", help="生成后自动用默认浏览器打开 report.html")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="msub", description="MSub (MindSubstrata) runtime CLI")
    sub = parser.add_subparsers(dest="command")

    p_lab = sub.add_parser("lab", help="启动本地 Web 实验台（实时观测 Python 内核）")
    p_lab.add_argument("--host", default="127.0.0.1", help="绑定地址（默认 127.0.0.1）")
    p_lab.add_argument("--port", type=int, default=8765, help="端口（默认 8765）")
    p_lab.add_argument("--backend", choices=["auto", "template", "llm"], default="template", help="推理流后端")
    p_lab.add_argument("--memory", choices=["embedding", "keyword"], default=None, help="记忆后端（默认自动选择）")
    p_lab.add_argument("--env", default=".env", help=".env 配置文件路径")
    p_lab.add_argument("-n", "--env-name", default=None, help="指定运行的存档环境名（默认 lab 沙盒档）")
    p_lab.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p_lab.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")
    p_lab.add_argument("--vision", action="store_true", help="同时启动视觉感知（默认桌面屏幕，可用 --vision-source 或 --camera 切换）")
    p_lab.add_argument("--camera", action="store_true", help="快捷开启单路摄像头监视器屏幕（与桌面屏幕二选一）")
    p_lab.add_argument("--vision-source", choices=["screen", "camera"], default=None, help="视觉屏幕源：screen（桌面）或 camera（摄像头监视器）")
    p_lab.add_argument("--camera-device", "--camera-index", dest="camera_device", default=None, help="摄像头编号、名称关键词或本地视频路径（留空自动优选物理摄像头）")
    p_lab.add_argument("--no-hud", action="store_true", help="开启视觉时隐藏桌面 HUD 或摄像头监视器小窗")
    p_lab.add_argument("--vision-interval-ms", type=int, default=250, help="视觉外周采样间隔（毫秒，默认 250）")

    p_serve = sub.add_parser("serve", aliases=["gateway"], help="启动常驻大脑守护进程与 Shell Gateway (WebSocket)")
    p_serve.add_argument("--host", default="127.0.0.1", help="绑定地址（默认 127.0.0.1）")
    p_serve.add_argument("--port", type=int, default=8765, help="端口（默认 8765）")
    p_serve.add_argument("--backend", choices=["auto", "llm", "template"], default="auto", help="推理流后端（默认 auto）")
    p_serve.add_argument("--memory", choices=["embedding", "keyword"], default=None, help="记忆后端（默认自动选择）")
    p_serve.add_argument("--env", default=".env", help=".env 配置文件路径")
    p_serve.add_argument("-n", "--env-name", default=None, help="指定运行的存档环境名（默认当前 activate 档，初始 main）")
    p_serve.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p_serve.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")
    p_serve.add_argument("--random-env", action="store_true", help="启用随机环境事件（常驻模式默认关闭）")
    p_serve.add_argument("--qq", action="store_true", help="同时在同进程内启动 QQ 外设壳并接入本地 Shell Gateway")
    p_serve.add_argument("--mail", action="store_true", help="同时在同进程内启动 Gmail 新邮件实时感知外设壳")
    p_serve.add_argument("--chat", action="store_true", help="同时打开本地桌面聊天窗外设壳 (chat_desktop)")
    p_serve.add_argument("--chat-channel", default=DEFAULT_CHAT_CHANNEL, help="桌面聊天窗注册通道名（默认 chat_desktop）")
    p_serve.add_argument("--vision", action="store_true", help="同时启动视觉感知（默认桌面屏幕，可用 --vision-source 或 --camera 切换）")
    p_serve.add_argument("--camera", action="store_true", help="快捷开启单路摄像头监视器屏幕（与桌面屏幕二选一）")
    p_serve.add_argument("--vision-source", choices=["screen", "camera"], default=None, help="视觉屏幕源：screen（桌面）或 camera（摄像头监视器）")
    p_serve.add_argument("--camera-device", "--camera-index", dest="camera_device", default=None, help="摄像头编号、名称关键词或本地视频路径（留空自动优选物理摄像头）")
    p_serve.add_argument("--no-hud", action="store_true", help="开启视觉时隐藏桌面 HUD 或摄像头监视器小窗")
    p_serve.add_argument("--vision-interval-ms", type=int, default=250, help="视觉外周采样间隔（毫秒，默认 250）")

    p_shell = sub.add_parser("shell", help="启动去脑留体的外设壳进程（接入常驻 Shell Gateway）")
    shell_sub = p_shell.add_subparsers(dest="shell_kind")

    p_shell_qq = shell_sub.add_parser("qq", help="启动 QQ 外设壳（OneBot v11 / NapCatQQ 正向 WebSocket）")
    p_shell_qq.add_argument("--env", default=".env", help="全局 .env 配置文件路径")
    p_shell_qq.add_argument("-n", "--env-name", default=None, help="读取哪一档的 .env 覆盖（默认当前 activate 档）")
    p_shell_qq.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p_shell_qq.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")
    p_shell_qq.add_argument("--ws-url", default=None, help="覆盖 MSUB_QQ_WS_URL")
    p_shell_qq.add_argument("--token", default=None, help="覆盖 MSUB_QQ_TOKEN")
    p_shell_qq.add_argument("--primary-user", default=None, help="覆盖 MSUB_QQ_PRIMARY_USER")
    p_shell_qq.add_argument("--gateway", default=None, help="覆盖大脑 Shell Gateway URL")
    p_shell_qq.add_argument("--channel", default=None, help="主通道名（默认 im_qq）")
    p_shell_qq.add_argument("--allow-any-private", action="store_true", help="临时允许任意私聊（仅调试用，默认关闭）")

    p_shell_mail = shell_sub.add_parser("mail", aliases=["gmail"], help="启动 Gmail 新邮件实时感知外设壳")
    p_shell_mail.add_argument("--env", default=".env", help="全局 .env 配置文件路径")
    p_shell_mail.add_argument("-n", "--env-name", default=None, help="读取哪一档的 .env 覆盖（默认当前 activate 档）")
    p_shell_mail.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p_shell_mail.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")
    p_shell_mail.add_argument("--gateway", default=None, help="覆盖大脑 Shell Gateway URL")
    p_shell_mail.add_argument("--sensor-id", default=None, help="感知源标识（默认 mail_gmail）")
    p_shell_mail.add_argument("--poll-interval", type=float, default=None, help="覆盖基础轮询间隔（秒，默认 25）")
    p_shell_mail.add_argument("--vip-senders", default=None, help="重要发件人邮箱或 @域名（逗号分隔）")
    p_shell_mail.add_argument("--include-promotions", action="store_true", help="不过滤促销/订阅邮件")
    p_shell_mail.add_argument("--no-startup-summary", action="store_true", help="冷启动时不发送未读态势摘要")

    p_shell_cli = shell_sub.add_parser("cli", help="启动本地终端交互调试壳")
    p_shell_cli.add_argument("--gateway", default="ws://127.0.0.1:8765/ws/shell", help="大脑 Shell Gateway URL")
    p_shell_cli.add_argument("--channel", default="cli_local", help="注册的通道名（默认 cli_local）")
    p_shell_cli.add_argument("--desc", default="本地终端调试壳", help="通道描述")

    p_shell_chat = shell_sub.add_parser("chat", help="以纯外设壳模式启动桌面聊天窗并接入已运行的大脑")
    p_shell_chat.add_argument("--env", default=".env", help="全局 .env 配置文件路径")
    p_shell_chat.add_argument("-n", "--env-name", default=None, help="目标存档环境名（默认当前 activate 档）")
    p_shell_chat.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p_shell_chat.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")
    p_shell_chat.add_argument("--gateway", default=None, help="覆盖大脑 Shell Gateway URL")
    p_shell_chat.add_argument("--channel", default=DEFAULT_CHAT_CHANNEL, help="注册的通道名（默认 chat_desktop）")
    p_shell_chat.add_argument("--opacity", type=float, default=0.82, help="窗口不透明度 0.25~1.0（默认 0.82）")
    p_shell_chat.add_argument("--passthrough", action="store_true", help="启动时开启除输入框外鼠标穿透")
    p_shell_chat.add_argument("--ui", choices=("auto", "whisper", "webview", "tk"), default="auto", help="界面模式（默认 auto：Windows 原生侧缘微光 HUD）")

    p_chat = sub.add_parser("chat", help="启动独立桌面聊天窗口（默认作为 chat_desktop 壳自动附着已有大脑）")
    p_chat.add_argument("--backend", choices=["auto", "llm", "template"], default="auto", help="推理流后端（默认 auto）")
    p_chat.add_argument("--memory", choices=["embedding", "keyword"], default=None, help="记忆后端（默认自动选择）")
    p_chat.add_argument("--env", default=".env", help=".env 配置文件路径")
    p_chat.add_argument("-n", "--env-name", default=None, help="指定运行的存档环境名（默认使用当前 activate 的档，初始为 main）")
    p_chat.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p_chat.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")
    p_chat.add_argument("--host", default="127.0.0.1", help="后台实验台绑定地址（默认 127.0.0.1）")
    p_chat.add_argument("--lab-port", type=int, default=8765, help="后台实验台端口（默认 8765）")
    p_chat.add_argument("--no-lab", action="store_true", help="不启动后台 Web 实验台")
    p_chat.add_argument("--random-env", action="store_true", help="启用随机环境事件（聊天模式默认关闭）")
    p_chat.add_argument("--qq", action="store_true", help="若网关上尚未挂载 QQ 壳，则顺带启动 QQ 外设壳")
    p_chat.add_argument("--mail", action="store_true", help="若网关上尚未挂载邮件感知壳，则顺带启动 Gmail 实时感知壳")
    p_chat.add_argument("--vision", action="store_true", help="同时启动视觉感知（默认桌面屏幕，可用 --vision-source 或 --camera 切换）")
    p_chat.add_argument("--camera", action="store_true", help="快捷开启单路摄像头监视器屏幕（与桌面屏幕二选一）")
    p_chat.add_argument("--vision-source", choices=["screen", "camera"], default=None, help="视觉屏幕源：screen（桌面）或 camera（摄像头监视器）")
    p_chat.add_argument("--camera-device", "--camera-index", dest="camera_device", default=None, help="摄像头编号、名称关键词或本地视频路径（留空自动优选物理摄像头）")
    p_chat.add_argument("--no-hud", action="store_true", help="开启视觉时隐藏桌面 HUD 或摄像头监视器小窗")
    p_chat.add_argument("--vision-interval-ms", type=int, default=250, help="视觉外周采样间隔（毫秒，默认 250）")
    p_chat.add_argument("--attach", action="store_true", help="仅附着已运行的常驻大脑（找不到则报错退出）")
    p_chat.add_argument("--gateway", default=None, help="显式指定要附着的大脑 Shell Gateway URL")
    p_chat.add_argument("--channel", default=DEFAULT_CHAT_CHANNEL, help="注册的通道名（默认 chat_desktop）")
    p_chat.add_argument("--opacity", type=float, default=0.82, help="窗口不透明度 0.25~1.0（默认 0.82）")
    p_chat.add_argument("--passthrough", action="store_true", help="启动时开启除输入框外鼠标穿透")
    p_chat.add_argument("--ui", choices=("auto", "whisper", "webview", "tk"), default="auto", help="界面模式（默认 auto：Windows 原生侧缘微光 HUD）")

    p_env = sub.add_parser("env", help="管理隔离的存档环境（类似 conda 环境）")
    env_sub = p_env.add_subparsers(dest="env_action")

    p_env_list = env_sub.add_parser("list", aliases=["ls"], help="列出所有存档环境")
    p_env_list.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_env_create = env_sub.add_parser("create", help="创建新存档环境（可从已有档克隆）")
    p_env_create.add_argument("name", nargs="?", default=None, help="新档位名称")
    p_env_create.add_argument("-n", "--env-name", default=None, help="新档位名称（可选 -n 写法）")
    p_env_create.add_argument("--clone", default=None, help="克隆源档位名称（仅复制 memory/ 和 tracks/）")
    p_env_create.add_argument("--desc", default="", help="档位说明")
    p_env_create.add_argument("--activate", action="store_true", help="创建后设为 chat 默认激活档位")
    p_env_create.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_env_act = env_sub.add_parser("activate", aliases=["use"], help="切换 chat 默认激活档位")
    p_env_act.add_argument("name", nargs="?", default=None, help="目标档位名称")
    p_env_act.add_argument("-n", "--env-name", default=None, help="目标档位名称（可选 -n 写法）")
    p_env_act.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_env_rm = env_sub.add_parser("remove", aliases=["rm", "delete"], help="删除指定存档环境")
    p_env_rm.add_argument("name", nargs="?", default=None, help="要删除的档位名称")
    p_env_rm.add_argument("-n", "--env-name", default=None, help="要删除的档位名称（可选 -n 写法）")
    p_env_rm.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_env_reset = env_sub.add_parser("reset", aliases=["clear"], help="清空指定档位的记忆与会话")
    p_env_reset.add_argument("name", nargs="?", default=None, help="要清空的档位名称")
    p_env_reset.add_argument("-n", "--env-name", default=None, help="要清空的档位名称（可选 -n 写法）")
    p_env_reset.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_env_info = env_sub.add_parser("info", help="查看档位详情")
    p_env_info.add_argument("name", nargs="?", default=None, help="档位名称（默认当前激活档位）")
    p_env_info.add_argument("-n", "--env-name", default=None, help="档位名称（可选 -n 写法）")
    p_env_info.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_env_persona = env_sub.add_parser("persona", help="查看或设置指定档位的人格提示词 (persona.md)")
    p_env_persona.add_argument("name", nargs="?", default=None, help="档位名称（默认当前激活档位）")
    p_env_persona.add_argument("-n", "--env-name", default=None, help="档位名称（可选 -n 写法）")
    p_env_persona.add_argument("--set", dest="set_text", default=None, help="直接写入一段人格提示词文本")
    p_env_persona.add_argument("--file", dest="file_path", default=None, help="从指定文本/Markdown 文件导入人格提示词")
    p_env_persona.add_argument("--clear", action="store_true", help="清空该档位的人格提示词")
    p_env_persona.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_envs = sub.add_parser("envs", help="env list 的快捷别名")
    p_envs.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")

    p_trace = sub.add_parser("trace", help="查看会话流水与截取诊断切片（动力学图 + 白盒因果报告）")
    trace_sub = p_trace.add_subparsers(dest="trace_action")

    p_trace_list = trace_sub.add_parser("list", aliases=["ls"], help="列出历史会话与已保存诊断切片")
    p_trace_list.add_argument("-n", "--env-name", default=None, help="目标存档环境名（默认当前 activate 档）")
    p_trace_list.add_argument("--data-root", default="data", help="多档存储根目录（默认 data）")
    p_trace_list.add_argument("--data-dir", default=None, help="直接指定单目录路径（覆盖多档模式）")

    p_trace_clip = trace_sub.add_parser("clip", help="截取指定时间段并导出 dynamics.svg / report.html / clip.jsonl")
    _add_clip_arguments(p_trace_clip)

    p_clip = sub.add_parser("clip", help="trace clip 的快捷别名：截取智能体时间段数据图像与行为报告")
    _add_clip_arguments(p_clip)

    p_vision = sub.add_parser("vision", help="启动 Stage 5 单屏双分辨率视觉监视器（桌面屏幕或单路摄像头）")
    p_vision.add_argument("--env", default=".env", help=".env 配置文件路径")
    p_vision.add_argument("--env-name", default=None, help="存档环境名（默认当前激活档位）")
    p_vision.add_argument("--data-root", default="data", help="多档位根目录")
    p_vision.add_argument("--backend", choices=("auto", "template", "llm"), default="auto")
    p_vision.add_argument("--memory", choices=("keyword", "embedding"), default=None)
    p_vision.add_argument("--duration", type=float, default=None, help="运行时长（秒），留空持续运行")
    p_vision.add_argument("--interval-ms", type=int, default=250, help="外周采样间隔（毫秒）")
    p_vision.add_argument("--source", "--vision-source", dest="vision_source", choices=("screen", "camera"), default=None, help="视觉屏幕源：screen（桌面）或 camera（摄像头监视器）")
    p_vision.add_argument("--camera", action="store_true", help="快捷切换到单路摄像头监视器屏幕")
    p_vision.add_argument("--camera-device", "--camera-index", dest="camera_device", default=None, help="摄像头编号、名称关键词或本地视频路径（留空自动优选物理摄像头）")
    p_vision.add_argument("--list-cameras", action="store_true", help="列出本机可用摄像头设备并退出")
    p_vision.add_argument("--no-hud", action="store_true", help="无窗口模式（隐藏桌面双色 HUD 或摄像头监视器小窗）")

    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["lab"])
    if args.command == "clip":
        try:
            return _handle_trace_clip(args)
        except (ValueError, FileNotFoundError, OSError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
    if args.command == "trace":
        action = getattr(args, "trace_action", None) or "list"
        try:
            if action in ("list", "ls"):
                return _handle_trace_list(args)
            if action == "clip":
                return _handle_trace_clip(args)
            print(f"未知 trace 子命令：{action}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError, OSError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
    if args.command == "envs":
        args.env_action = "list"
        return _handle_env_command(args)
    if args.command == "env":
        if not args.env_action:
            args.env_action = "list"
            args.data_root = getattr(args, "data_root", "data")
        return _handle_env_command(args)
    if args.command == "lab":
        try:
            return asyncio.run(_run_lab(args))
        except (FileNotFoundError, ProfileInUseError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0
    if args.command in ("serve", "gateway"):
        try:
            if getattr(args, "chat", False):
                if args.data_dir:
                    cfg = LabConfig.load(args.env, profile_dir=args.data_dir)
                    vis_enabled, vis_source, vis_cam_dev = _resolve_cli_vision(args, cfg)
                    return run_desktop_chat(
                        cfg,
                        backend=args.backend,
                        memory=args.memory,
                        data_dir=args.data_dir,
                        host=args.host,
                        enable_lab=True,
                        lab_port=args.port,
                        random_env=args.random_env,
                        seed_default_drive=False,
                        env_path=args.env,
                        channel=args.chat_channel,
                        attach_mode="host_only",
                        enable_qq=bool(args.qq),
                        enable_mail=bool(args.mail),
                        enable_vision=vis_enabled,
                        vision_source=vis_source,
                        camera_device=vis_cam_dev,
                        vision_hud=not bool(args.no_hud),
                        vision_interval_ms=args.vision_interval_ms,
                    )
                pm = ProfileManager(args.data_root)
                info = pm.resolve_for_chat(args.env_name)
                cfg = LabConfig.load(args.env, profile_dir=info.path)
                vis_enabled, vis_source, vis_cam_dev = _resolve_cli_vision(args, cfg)
                return run_desktop_chat(
                    cfg,
                    backend=args.backend,
                    memory=args.memory,
                    data_dir=info.path,
                    host=args.host,
                    enable_lab=True,
                    lab_port=args.port,
                    random_env=args.random_env,
                    profile_manager=pm,
                    profile_name=info.name,
                    shared_gmail_dir=pm.shared_gmail_dir,
                    seed_default_drive=False,
                    env_path=args.env,
                    channel=args.chat_channel,
                    attach_mode="host_only",
                    enable_qq=bool(args.qq),
                    enable_mail=bool(args.mail),
                    enable_vision=vis_enabled,
                    vision_source=vis_source,
                    camera_device=vis_cam_dev,
                    vision_hud=not bool(args.no_hud),
                    vision_interval_ms=args.vision_interval_ms,
                )
            return asyncio.run(_run_serve(args))
        except (ValueError, FileNotFoundError, ProfileInUseError, ConnectionError, GmailError, OSError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0
    if args.command == "shell":
        try:
            if args.shell_kind == "qq":
                return asyncio.run(_run_shell_qq(args))
            if args.shell_kind in ("mail", "gmail"):
                return asyncio.run(_run_shell_mail(args))
            if args.shell_kind == "cli":
                return asyncio.run(_run_shell_cli(args))
            if args.shell_kind == "chat":
                if args.data_dir:
                    cfg = LabConfig.load(args.env, profile_dir=args.data_dir)
                    return run_desktop_chat(
                        cfg,
                        data_dir=args.data_dir,
                        env_path=args.env,
                        channel=args.channel,
                        attach_mode="attach_only",
                        gateway_url=args.gateway,
                        opacity=args.opacity,
                        passthrough=bool(args.passthrough),
                        ui_mode=args.ui,
                    )
                pm = ProfileManager(args.data_root)
                info = pm.resolve_for_chat(args.env_name)
                cfg = LabConfig.load(args.env, profile_dir=info.path)
                return run_desktop_chat(
                    cfg,
                    data_dir=info.path,
                    profile_manager=pm,
                    profile_name=info.name,
                    env_path=args.env,
                    channel=args.channel,
                    attach_mode="attach_only",
                    gateway_url=args.gateway,
                    opacity=args.opacity,
                    passthrough=bool(args.passthrough),
                    ui_mode=args.ui,
                )
            print("错误：请指定外设壳类型（qq、mail、chat 或 cli）", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError, ConnectionError, GmailError, OSError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0
    if args.command == "chat":
        try:
            mode = "attach_only" if (args.attach or args.gateway) else "auto"
            if args.data_dir:
                cfg = LabConfig.load(args.env, profile_dir=args.data_dir)
                vis_enabled, vis_source, vis_cam_dev = _resolve_cli_vision(args, cfg)
                return run_desktop_chat(
                    cfg,
                    backend=args.backend,
                    memory=args.memory,
                    data_dir=args.data_dir,
                    host=args.host,
                    enable_lab=not args.no_lab,
                    lab_port=args.lab_port,
                    random_env=args.random_env,
                    env_path=args.env,
                    channel=args.channel,
                    attach_mode=mode,
                    gateway_url=args.gateway,
                    enable_qq=bool(args.qq),
                    enable_mail=bool(args.mail),
                    enable_vision=vis_enabled,
                    vision_source=vis_source,
                    camera_device=vis_cam_dev,
                    vision_hud=not bool(args.no_hud),
                    vision_interval_ms=args.vision_interval_ms,
                    opacity=args.opacity,
                    passthrough=bool(args.passthrough),
                    ui_mode=args.ui,
                )
            pm = ProfileManager(args.data_root)
            info = pm.resolve_for_chat(args.env_name)
            cfg = LabConfig.load(args.env, profile_dir=info.path)
            vis_enabled, vis_source, vis_cam_dev = _resolve_cli_vision(args, cfg)
            return run_desktop_chat(
                cfg,
                backend=args.backend,
                memory=args.memory,
                data_dir=info.path,
                host=args.host,
                enable_lab=not args.no_lab,
                lab_port=args.lab_port,
                random_env=args.random_env,
                profile_manager=pm,
                profile_name=info.name,
                shared_gmail_dir=pm.shared_gmail_dir,
                seed_default_drive=False,
                env_path=args.env,
                channel=args.channel,
                attach_mode=mode,
                gateway_url=args.gateway,
                enable_qq=bool(args.qq),
                enable_mail=bool(args.mail),
                enable_vision=vis_enabled,
                vision_source=vis_source,
                camera_device=vis_cam_dev,
                vision_hud=not bool(args.no_hud),
                vision_interval_ms=args.vision_interval_ms,
                opacity=args.opacity,
                passthrough=bool(args.passthrough),
                ui_mode=args.ui,
            )
        except (ValueError, FileNotFoundError, ProfileInUseError, ConnectionError, GmailError, OSError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0
    if args.command == "vision":
        try:
            return asyncio.run(_run_vision(args))
        except (ValueError, FileNotFoundError, ProfileInUseError, OSError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

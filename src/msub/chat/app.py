"""Standalone desktop chat window runner hosting MSub in a background asyncio thread."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlsplit

from msub.adapters import EmbeddingClient, LabConfig, QQShellConfig
from msub.chat.bridge import (
    DEFAULT_CHAT_CHANNEL,
    DEFAULT_CHAT_CHANNEL_DESC,
    DesktopChatBridge,
    _RemoteBrainMirror,
)
from msub.chat.overlay_win32 import Win32OverlayController, resolve_root_hwnd
from msub.lab import LabServer, LabSession
from msub.profiles import ProfileManager, discover_running_brain
from msub.shells import GatewayShellClient, GmailShell, OneBotQQShell

_CHAT_HTML_PATH = Path(__file__).resolve().parent / "chat.html"


def load_chat_html() -> str:
    """Read the self-contained desktop chat HTML document."""
    return _CHAT_HTML_PATH.read_text(encoding="utf-8")


def resolve_chat_backend(requested: str, config: LabConfig) -> str:
    """Resolve 'auto' backend choice: prefer real LLM when configured in .env."""
    if requested == "auto":
        return "llm" if config.llm is not None else "template"
    return requested


def _gateway_to_lab_url(gw_url: str) -> str:
    parsed = urlsplit(str(gw_url).strip())
    scheme = "https" if parsed.scheme == "wss" else "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    return f"{scheme}://{host}:{port}"


def _probe_lab_state(lab_url: str, timeout: float = 0.8) -> dict[str, Any] | None:
    import json
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"{lab_url.rstrip('/')}/api/state", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) and data.get("session_id") else None
    except (OSError, ValueError):
        return None


def _probe_online_channels(lab_url: str, timeout: float = 0.8) -> dict[str, str]:
    import json
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"{lab_url.rstrip('/')}/api/shells", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        shells = data.get("shells") if isinstance(data, dict) else None
        channels = shells.get("channels") if isinstance(shells, dict) else None
        return dict(channels) if isinstance(channels, dict) else {}
    except (OSError, ValueError):
        return {}


def _probe_online_sensors(lab_url: str, timeout: float = 0.8) -> dict[str, str]:
    import json
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"{lab_url.rstrip('/')}/api/shells", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        shells = data.get("shells") if isinstance(data, dict) else None
        sensors = shells.get("sensors") if isinstance(shells, dict) else None
        return dict(sensors) if isinstance(sensors, dict) else {}
    except (OSError, ValueError):
        return {}


def _probe_profiles_enabled(lab_url: str, timeout: float = 0.8) -> bool:
    import json
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"{lab_url.rstrip('/')}/api/profiles", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return bool(data.get("enabled")) if isinstance(data, dict) else False
    except (OSError, ValueError):
        return False


class BackgroundChatRuntime:
    """Runs desktop chat either attached as a thin shell to an existing brain or hosting one."""

    def __init__(
        self,
        config: LabConfig,
        *,
        backend: str = "auto",
        memory: str | None = None,
        data_dir: str | Path = "data",
        host: str = "127.0.0.1",
        enable_lab: bool = True,
        lab_port: int = 8765,
        random_env: bool = False,
        profile_manager: ProfileManager | None = None,
        profile_name: str | None = None,
        shared_gmail_dir: str | Path | None = None,
        seed_default_drive: bool = False,
        env_path: str | Path | None = None,
        channel: str = DEFAULT_CHAT_CHANNEL,
        channel_description: str = DEFAULT_CHAT_CHANNEL_DESC,
        attach_mode: str = "auto",
        gateway_url: str | None = None,
        enable_qq: bool = False,
        enable_mail: bool = False,
        enable_vision: bool = False,
        vision_source: str | None = None,
        camera_device: str | int | None = None,
        vision_hud: bool = True,
        vision_interval_ms: int = 250,
    ) -> None:
        self._config = config
        self._auto_backend = backend == "auto"
        self._backend = resolve_chat_backend(backend, config)
        self._memory = memory
        self._data_dir = Path(data_dir)
        self._host = host
        self._enable_lab = bool(enable_lab)
        self._lab_port = int(lab_port)
        self._random_env = bool(random_env)
        self._profile_manager = profile_manager
        self._profile_name = profile_name
        self._shared_gmail_dir = Path(shared_gmail_dir) if shared_gmail_dir is not None else None
        self._seed_default_drive = bool(seed_default_drive)
        self._env_path = Path(env_path) if env_path is not None else None
        self._channel = str(channel or DEFAULT_CHAT_CHANNEL).strip().lower() or DEFAULT_CHAT_CHANNEL
        self._channel_description = str(channel_description or DEFAULT_CHAT_CHANNEL_DESC).strip()
        self._attach_mode = str(attach_mode or "auto").strip().lower()
        self._requested_gateway_url = str(gateway_url).strip() if gateway_url else None
        self._enable_qq = bool(enable_qq)
        self._enable_mail = bool(enable_mail)
        self._enable_vision = bool(enable_vision)
        self._vision_source = vision_source
        self._camera_device = camera_device
        self._vision_hud = bool(vision_hud)
        self._vision_interval_ms = max(50, int(vision_interval_ms))

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._startup_error: BaseException | None = None
        self._attached: bool = False
        self._gateway_url: str | None = None

        self.session: LabSession | None = None
        self.server: LabServer | None = None
        self.lab_url: str | None = None
        self.shell_client: GatewayShellClient | None = None
        self.qq_shell: OneBotQQShell | None = None
        self.mail_shell: GmailShell | None = None
        self.vision_controller: Any = None
        self.remote: _RemoteBrainMirror | None = None
        self.bridge: DesktopChatBridge | None = None

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def channel(self) -> str:
        return self._channel

    @property
    def gateway_url(self) -> str | None:
        return self._gateway_url

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            raise RuntimeError("BackgroundChatRuntime is not started")
        return self._loop

    def start(self, timeout: float = 15.0) -> DesktopChatBridge:
        if self._thread is not None:
            assert self.bridge is not None
            return self.bridge

        self._ready.clear()
        self._startup_error = None
        self._thread = threading.Thread(target=self._thread_main, name="m-agent-chat-runtime", daemon=True)
        self._thread.start()

        if not self._ready.wait(timeout=timeout):
            raise TimeoutError("Timed out starting MSub background runtime")
        if self._startup_error is not None:
            raise self._startup_error
        assert self.bridge is not None
        return self.bridge

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._run_async(loop))
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()

    def _make_shell_client(self, gw_url: str) -> GatewayShellClient:
        return GatewayShellClient(
            gw_url,
            channels={self._channel: self._channel_description},
            channel_meta={
                self._channel: {
                    "scope": "private",
                    "platform": "desktop",
                    "bound_role": "owner",
                }
            },
            modalities=("text",),
            log=lambda _msg: None,
        )

    async def _run_async(self, loop: asyncio.AbstractEventLoop) -> None:
        stop_event = asyncio.Event()
        self._stop_event = stop_event
        shell_task: asyncio.Task[None] | None = None
        qq_task: asyncio.Task[None] | None = None
        mail_task: asyncio.Task[None] | None = None
        vision_task: asyncio.Task[None] | None = None

        attach_target: tuple[str, str] | None = None
        if self._requested_gateway_url or self._attach_mode == "attach_only":
            if self._requested_gateway_url:
                gw_url = self._requested_gateway_url
                lab_url = _gateway_to_lab_url(gw_url)
            else:
                found = discover_running_brain(self._data_dir)
                if found is not None:
                    lab_url = str(found["lab_url"])
                    gw_url = str(found["gateway_url"])
                else:
                    connect_host = "127.0.0.1" if self._host in ("0.0.0.0", "::", "") else self._host
                    lab_url = f"http://{connect_host}:{self._lab_port}"
                    gw_url = f"ws://{connect_host}:{self._lab_port}/ws/shell"
            if await asyncio.to_thread(_probe_lab_state, lab_url) is None:
                raise ConnectionError(
                    f"未检测到正在运行的常驻大脑（{gw_url}），请先启动 serve 或去掉 --attach"
                )
            attach_target = (lab_url, gw_url)
        elif self._attach_mode == "auto" and self._enable_lab:
            found = await asyncio.to_thread(discover_running_brain, self._data_dir)
            if found is not None:
                attach_target = (str(found["lab_url"]), str(found["gateway_url"]))

        if attach_target is not None:
            lab_url, gw_url = attach_target
            self._attached = True
            self.lab_url = lab_url
            self._gateway_url = gw_url

            remote = _RemoteBrainMirror(lab_url)
            remote.profiles_enabled = await asyncio.to_thread(_probe_profiles_enabled, lab_url)
            remote.start()
            self.remote = remote

            shell_client = self._make_shell_client(gw_url)
            self.shell_client = shell_client
            shell_task = asyncio.create_task(shell_client.run_forever())

            await asyncio.wait_for(shell_client.connected_event.wait(), timeout=5.0)
            await asyncio.wait_for(remote.ready_event.wait(), timeout=5.0)

            self.bridge = DesktopChatBridge(
                None,
                loop,
                lab_url=lab_url,
                shell_client=shell_client,
                remote=remote,
                local_channel=self._channel,
            )
        else:
            self._attached = False
            session = await LabSession.create(
                self._config,
                backend=self._backend,
                memory=self._memory,
                data_dir=self._data_dir,
                env_random=self._random_env,
                seed_default_drive=self._seed_default_drive,
                profile_name=self._profile_name,
                shared_gmail_dir=self._shared_gmail_dir,
                fallback_persona_root=(self._profile_manager.root_dir if self._profile_manager is not None else None),
                env_path=self._env_path,
                auto_backend=self._auto_backend,
            )
            self.session = session

            if self._enable_lab:
                server = LabServer(
                    session,
                    host=self._host,
                    port=self._lab_port,
                    profile_manager=self._profile_manager,
                )
                try:
                    await server.start()
                except OSError:
                    server = LabServer(
                        session,
                        host=self._host,
                        port=0,
                        profile_manager=self._profile_manager,
                    )
                    await server.start()
                self.server = server
                connect_host = "127.0.0.1" if self._host in ("0.0.0.0", "::", "") else self._host
                self.lab_url = f"http://{connect_host}:{server.bound_port}"
                self._gateway_url = f"ws://{connect_host}:{server.bound_port}/ws/shell"

                shell_client = self._make_shell_client(self._gateway_url)
                self.shell_client = shell_client
                shell_task = asyncio.create_task(shell_client.run_forever())
                await asyncio.wait_for(shell_client.connected_event.wait(), timeout=5.0)
            else:
                desktop_meta = {
                    "modalities": ["text"],
                    "channels": {self._channel: self._channel_description},
                    "channel_meta": {
                        self._channel: {
                            "scope": "private",
                            "platform": "desktop",
                            "bound_role": "owner",
                        }
                    },
                    "identities": [],
                }
                session.set_available_channels(
                    {self._channel: self._channel_description},
                    reality_state=desktop_meta,
                )
                session.subscribe_reset(
                    lambda: session.set_available_channels(
                        {self._channel: self._channel_description},
                        reality_state=desktop_meta,
                    )
                )

            self.bridge = DesktopChatBridge(
                session,
                loop,
                lab_url=self.lab_url,
                profile_manager=self._profile_manager,
                shell_client=self.shell_client,
                local_channel=self._channel,
            )

        if self._enable_qq and self._gateway_url:
            qcfg = self._config.qq
            online = (
                await asyncio.to_thread(_probe_online_channels, self.lab_url)
                if (self._attached and self.lab_url)
                else (self.server.gateway.online_channels if self.server is not None else {})
            )
            if qcfg.channel not in online:
                qq_cfg = QQShellConfig(
                    ws_url=qcfg.ws_url,
                    token=qcfg.token,
                    primary_user=qcfg.primary_user,
                    allowed_users=qcfg.allowed_users,
                    allowed_groups=qcfg.allowed_groups,
                    gateway_url=self._gateway_url,
                    channel=qcfg.channel,
                )
                qq_shell = OneBotQQShell(qq_cfg)
                self.qq_shell = qq_shell
                qq_task = asyncio.create_task(qq_shell.run_forever())

        if self._enable_mail and self._gateway_url:
            mcfg = self._config.mail
            online_sensors = (
                await asyncio.to_thread(_probe_online_sensors, self.lab_url)
                if (self._attached and self.lab_url)
                else (self.server.gateway.online_sensors if self.server is not None else {})
            )
            if mcfg.sensor_id not in online_sensors:
                mail_shell = GmailShell(
                    self._config,
                    mail_config=replace(mcfg, gateway_url=self._gateway_url),
                    data_dir=self._data_dir,
                    shared_gmail_dir=self._shared_gmail_dir,
                )
                self.mail_shell = mail_shell
                mail_task = asyncio.create_task(mail_shell.run_forever())

        if self._enable_vision:
            from msub.vision import build_vision_controller, normalize_vision_source

            eff_source = normalize_vision_source(
                self._vision_source if self._vision_source is not None else self._config.vision.source
            )
            if not self._attached and self.session is not None:
                vision_ctrl = build_vision_controller(
                    self.session,
                    self._config,
                    source=eff_source,
                    camera_device=self._camera_device,
                    enable_hud=self._vision_hud,
                    sample_interval_ms=self._vision_interval_ms,
                )
                self.vision_controller = vision_ctrl
                vision_task = asyncio.create_task(vision_ctrl.run())
            elif self._attached and self.lab_url:
                online_sensors = await asyncio.to_thread(_probe_online_sensors, self.lab_url)
                expected_sensor = "vision_camera" if eff_source == "camera" else "vision_desktop"
                if expected_sensor not in online_sensors:
                    import sys as _sys

                    hint = "摄像头监视器" if eff_source == "camera" else "屏幕视觉监视器"
                    flag = "--camera" if eff_source == "camera" else "--vision"
                    print(
                        f"警告：已附着的大脑未开启 {hint}；如需开启请重启大脑并加上 {flag}。",
                        file=_sys.stderr,
                        flush=True,
                    )

        self._ready.set()

        try:
            await stop_event.wait()
        finally:
            if self.vision_controller is not None:
                self.vision_controller.stop()
                self.vision_controller = None
            if vision_task is not None:
                vision_task.cancel()
                await asyncio.gather(vision_task, return_exceptions=True)
            if self.mail_shell is not None:
                self.mail_shell.stop()
                self.mail_shell = None
            if mail_task is not None:
                mail_task.cancel()
                await asyncio.gather(mail_task, return_exceptions=True)
            if self.qq_shell is not None:
                self.qq_shell.stop()
                self.qq_shell = None
            if qq_task is not None:
                qq_task.cancel()
                await asyncio.gather(qq_task, return_exceptions=True)
            if self.shell_client is not None:
                await self.shell_client.close()
                self.shell_client = None
            if shell_task is not None:
                shell_task.cancel()
                await asyncio.gather(shell_task, return_exceptions=True)
            if self.remote is not None:
                await self.remote.stop()
                self.remote = None
            if self.server is not None:
                await self.server.close()
                self.server = None
            elif self.session is not None:
                self.session.close()
            self.session = None

    def stop(self, timeout: float = 5.0) -> None:
        loop = self._loop
        stop_event = self._stop_event
        if loop is not None and stop_event is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop_event.set)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


def _run_tk_fallback(
    bridge: DesktopChatBridge,
    overlay: Win32OverlayController | None = None,
) -> int:
    """Minimal stdlib tkinter fallback when pywebview is not installed."""
    import tkinter as tk
    from tkinter import messagebox, simpledialog

    root = tk.Tk()
    root.title("MSub")
    sw = max(800, root.winfo_screenwidth())
    win_w, win_h = 360, 500
    root.geometry(f"{win_w}x{win_h}+{max(8, sw - win_w - 16)}+36")
    root.minsize(260, 92)
    root.configure(bg="#0b0f17")
    if overlay is not None:
        st0 = overlay.state()
        root.attributes("-topmost", bool(st0["always_on_top"]))
        root.attributes("-alpha", float(st0["opacity"]))
        root.update_idletasks()
        overlay.attach(
            resolve_root_hwnd(root.winfo_id()),
            close_callback=root.destroy,
            position_top_right=True,
        )

    init_info = bridge.get_init()
    show_inner = tk.BooleanVar(value=False)
    items: list[dict[str, Any]] = []
    state = {"session_id": "", "last_seq": 0, "profile_name": str(init_info.get("profile_name") or "")}

    bar = tk.Frame(root, bg="#0f1522", height=40)
    bar.pack(fill=tk.X)

    info_lbl = tk.Label(bar, text="", bg="#0f1522", fg="#e5ecf6", font=("Segoe UI", 9))
    info_lbl.pack(side=tk.LEFT, padx=10, pady=8)

    log = tk.Text(
        root,
        bg="#0b0f17",
        fg="#e5ecf6",
        insertbackground="#e5ecf6",
        relief=tk.FLAT,
        wrap=tk.WORD,
        font=("Microsoft YaHei UI", 10),
        state=tk.DISABLED,
    )
    log.tag_configure("user", foreground="#93c5fd")
    log.tag_configure("agent", foreground="#e5ecf6")
    log.tag_configure("inner", foreground="#8492a6")
    log.tag_configure("error", foreground="#fda4af")
    log.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

    def _rerender() -> None:
        log.configure(state=tk.NORMAL)
        log.delete("1.0", tk.END)
        for ev in items:
            role = ev.get("role")
            if role == "inner" and not show_inner.get():
                continue
            if role == "user":
                log.insert(tk.END, f"{ev.get('text', '')}\n\n", "user")
            elif role == "agent":
                log.insert(tk.END, f"{ev.get('text', '')}\n\n", "agent")
            elif role == "inner":
                log.insert(tk.END, f"[{ev.get('tag', '')}] {ev.get('text', '')}\n", "inner")
            elif role == "error":
                log.insert(tk.END, f"{ev.get('text', '')}\n", "error")
        log.configure(state=tk.DISABLED)
        log.see(tk.END)

    def _toggle_inner() -> None:
        show_inner.set(not show_inner.get())
        _rerender()

    def _open_profiles_dialog() -> None:
        dlg = tk.Toplevel(root)
        dlg.title("存档环境（档位）管理")
        dlg.geometry("360x320")
        dlg.configure(bg="#0f1522")
        dlg.transient(root)
        dlg.grab_set()

        listbox = tk.Listbox(
            dlg,
            bg="#0b0f17",
            fg="#e5ecf6",
            selectbackground="#1d4ed8",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 10),
        )
        listbox.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 8))
        names_cache: list[str] = []
        cur_cache = {"name": ""}

        def _refresh() -> None:
            res = bridge.list_profiles()
            listbox.delete(0, tk.END)
            names_cache.clear()
            if not res.get("ok"):
                return
            cur_cache["name"] = str(res.get("current") or "")
            for p in res.get("profiles") or []:
                nm = str(p["name"])
                mark = "* " if nm == cur_cache["name"] else "  "
                names_cache.append(nm)
                listbox.insert(
                    tk.END,
                    f"{mark}{nm}  (记忆 {p['memory_count']} · 归档 {p['archive_count']})",
                )
            if cur_cache["name"] in names_cache:
                idx = names_cache.index(cur_cache["name"])
                listbox.selection_set(idx)
                listbox.activate(idx)

        def _selected_name() -> str | None:
            sel = listbox.curselection()
            if not sel:
                return None
            idx = int(sel[0])
            return names_cache[idx] if 0 <= idx < len(names_cache) else None

        def _do_switch(_event: Any = None) -> None:
            nm = _selected_name()
            if not nm:
                return
            res = bridge.switch_profile(nm)
            if not res.get("ok"):
                messagebox.showerror("切换失败", str(res.get("error") or ""), parent=dlg)
                return
            items.clear()
            state["last_seq"] = 0
            _rerender()
            dlg.destroy()

        def _do_create() -> None:
            new_name = simpledialog.askstring("新建空白档", "输入新档名称（如 work、日常）：", parent=dlg)
            if not new_name:
                return
            res = bridge.create_profile(new_name)
            if not res.get("ok"):
                messagebox.showerror("创建失败", str(res.get("error") or ""), parent=dlg)
                return
            items.clear()
            state["last_seq"] = 0
            _rerender()
            dlg.destroy()

        def _do_clone() -> None:
            cur = cur_cache["name"] or "main"
            new_name = simpledialog.askstring("克隆当前档", f"基于当前档 [{cur}] 另存为新档：", parent=dlg)
            if not new_name:
                return
            res = bridge.create_profile(new_name, clone_from=cur)
            if not res.get("ok"):
                messagebox.showerror("克隆失败", str(res.get("error") or ""), parent=dlg)
                return
            items.clear()
            state["last_seq"] = 0
            _rerender()
            dlg.destroy()

        def _do_remove() -> None:
            nm = _selected_name()
            if not nm:
                return
            if not messagebox.askyesno("删除档位", f"确认删除存档 '{nm}' 及其全部记忆与记录？", parent=dlg):
                return
            res = bridge.remove_profile(nm)
            if not res.get("ok"):
                messagebox.showerror("删除失败", str(res.get("error") or ""), parent=dlg)
                return
            _refresh()

        listbox.bind("<Double-Button-1>", _do_switch)

        btn_row = tk.Frame(dlg, bg="#0f1522")
        btn_row.pack(fill=tk.X, padx=12, pady=(0, 12))
        for label, cmd in (
            ("切换至此档", _do_switch),
            ("新建空白档", _do_create),
            ("克隆当前档", _do_clone),
            ("删除选中档", _do_remove),
        ):
            tk.Button(
                btn_row,
                text=label,
                command=cmd,
                relief=tk.FLAT,
                bg="#151c2c",
                fg="#e5ecf6",
                font=("Microsoft YaHei UI", 9),
                padx=6,
                pady=4,
            ).pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)

        _refresh()

    tk.Button(bar, text="清空", command=lambda: (bridge.reset_session(), items.clear(), _rerender()), relief=tk.FLAT, bg="#151c2c", fg="#94a3b8").pack(side=tk.RIGHT, padx=2, pady=6)
    tk.Button(bar, text="内心", command=_toggle_inner, relief=tk.FLAT, bg="#151c2c", fg="#94a3b8").pack(side=tk.RIGHT, padx=2, pady=6)
    if overlay is not None:
        def _toggle_tk_pass() -> None:
            st = overlay.state()
            nxt = not bool(st["passthrough"])
            overlay.set_passthrough(nxt)
            pass_btn.configure(fg="#7dd3fc" if nxt else "#94a3b8")

        pass_btn = tk.Button(bar, text="穿透", command=_toggle_tk_pass, relief=tk.FLAT, bg="#151c2c", fg="#94a3b8")
        pass_btn.pack(side=tk.RIGHT, padx=2, pady=6)

        def _on_tk_alpha(val: str) -> None:
            try:
                v = max(0.25, min(1.0, float(val) / 100.0))
                root.attributes("-alpha", v)
                overlay.set_opacity(v)
            except Exception:
                pass

        alpha_scale = tk.Scale(
            bar, from_=25, to=100, orient=tk.HORIZONTAL, showvalue=False,
            length=56, command=_on_tk_alpha, bg="#0f1522", troughcolor="#1e293b",
            highlightthickness=0, bd=0,
        )
        alpha_scale.set(int(round(float(overlay.state()["opacity"]) * 100)))
        alpha_scale.pack(side=tk.RIGHT, padx=2, pady=6)
    if init_info.get("profiles_enabled"):
        tk.Button(bar, text="档位", command=_open_profiles_dialog, relief=tk.FLAT, bg="#151c2c", fg="#94a3b8").pack(side=tk.RIGHT, padx=2, pady=6)

    entry = tk.Entry(root, bg="#111827", fg="#e5ecf6", insertbackground="#e5ecf6", relief=tk.FLAT, font=("Microsoft YaHei UI", 10))
    entry.pack(fill=tk.X, padx=10, pady=(0, 10), ipady=6)
    entry.focus_set()

    def _send(_event: Any = None) -> str:
        text = entry.get().strip()
        if text:
            entry.delete(0, tk.END)
            bridge.send_message(text)
        return "break"

    entry.bind("<Return>", _send)

    def _poll() -> None:
        try:
            res = bridge.poll_events(state["last_seq"], state["session_id"])
            bname = str(res.get("backend_name", ""))
            pname = str(res.get("profile_name") or "")
            if pname:
                info_lbl.configure(text=f"{bname}  [{pname}]")
                if state["profile_name"] != pname:
                    state["profile_name"] = pname
                    root.title(f"MSub [{pname}]")
            else:
                info_lbl.configure(text=bname)
            if res.get("reset"):
                items.clear()
                state["last_seq"] = 0
                _rerender()
            state["session_id"] = str(res.get("session_id", ""))
            new_evs = res.get("events") or []
            if new_evs:
                items.extend(new_evs)
                _rerender()
            state["last_seq"] = int(res.get("last_seq", state["last_seq"]))
        except Exception:
            pass
        root.after(150, _poll)

    _poll()
    root.mainloop()
    return 0


def run_desktop_chat(
    config: LabConfig,
    *,
    backend: str = "auto",
    memory: str | None = None,
    data_dir: str | Path = "data",
    host: str = "127.0.0.1",
    enable_lab: bool = True,
    lab_port: int = 8765,
    random_env: bool = False,
    profile_manager: ProfileManager | None = None,
    profile_name: str | None = None,
    shared_gmail_dir: str | Path | None = None,
    seed_default_drive: bool = False,
    env_path: str | Path | None = None,
    channel: str = DEFAULT_CHAT_CHANNEL,
    attach_mode: str = "auto",
    gateway_url: str | None = None,
    enable_qq: bool = False,
    enable_mail: bool = False,
    enable_vision: bool = False,
    vision_source: str | None = None,
    camera_device: str | int | None = None,
    vision_hud: bool = True,
    vision_interval_ms: int = 250,
    opacity: float = 0.82,
    always_on_top: bool = True,
    passthrough: bool = False,
    ui_mode: str = "auto",
) -> int:
    """Launch the standalone desktop chat window as a thin shell (auto-attaching or hosting)."""
    runtime = BackgroundChatRuntime(
        config,
        backend=backend,
        memory=memory,
        data_dir=data_dir,
        host=host,
        enable_lab=enable_lab,
        lab_port=lab_port,
        random_env=random_env,
        profile_manager=profile_manager,
        profile_name=profile_name,
        shared_gmail_dir=shared_gmail_dir,
        seed_default_drive=seed_default_drive,
        env_path=env_path,
        channel=channel,
        attach_mode=attach_mode,
        gateway_url=gateway_url,
        enable_qq=enable_qq,
        enable_mail=enable_mail,
        enable_vision=enable_vision,
        vision_source=vision_source,
        camera_device=camera_device,
        vision_hud=vision_hud,
        vision_interval_ms=vision_interval_ms,
    )
    bridge = runtime.start()
    overlay = Win32OverlayController(
        opacity=opacity,
        always_on_top=always_on_top,
        passthrough=passthrough,
        logical_width=360,
        logical_height=500,
        margin_right=16,
        margin_top=36,
    )
    bridge.set_overlay(overlay)
    try:
        info = bridge.get_init()
        mode_str = "attached" if runtime.is_attached else "hosted"
        line = f"MSub chat ({mode_str}, ch={runtime.channel}): backend={info['backend_name']}"
        if info.get("profile_name"):
            line += f"  env={info['profile_name']}"
        if runtime.lab_url:
            line += f"  lab={runtime.lab_url}"
        if runtime.qq_shell is not None:
            line += "  qq=on"
        if runtime.mail_shell is not None:
            line += "  mail=on"
        if runtime.vision_controller is not None:
            hud_tag = "hud" if vision_hud else "headless"
            if getattr(runtime.vision_controller, "is_camera_monitor", False):
                line += f"  vision=camera({hud_tag})"
            else:
                line += f"  vision={hud_tag}"
        print(line, flush=True)

        import sys as _sys

        mode = str(ui_mode or "auto").strip().lower()
        if _sys.platform == "win32" and mode in ("auto", "whisper"):
            from msub.chat.whisper_win32 import run_edge_whisper_hud

            return run_edge_whisper_hud(
                bridge,
                opacity=opacity,
                always_on_top=always_on_top,
                passthrough=passthrough,
            )
        if mode == "tk":
            return _run_tk_fallback(bridge, overlay=overlay)

        try:
            import webview  # type: ignore[import-untyped]
        except ImportError:
            if _sys.platform == "win32":
                from msub.chat.whisper_win32 import run_edge_whisper_hud

                return run_edge_whisper_hud(
                    bridge,
                    opacity=opacity,
                    always_on_top=always_on_top,
                    passthrough=passthrough,
                )
            return _run_tk_fallback(bridge, overlay=overlay)

        win = webview.create_window(
            "MSub",
            html=load_chat_html(),
            js_api=bridge,
            width=360,
            height=500,
            min_size=(260, 76),
            frameless=True,
            easy_drag=False,
            on_top=always_on_top,
            shadow=True,
            background_color="#0B0F17",
            text_select=True,
        )

        def _on_started() -> None:
            import sys as _sys

            if _sys.platform != "win32":
                return
            try:
                native = getattr(win, "native", None)
                if native is not None and hasattr(native, "Handle"):
                    hwnd = int(native.Handle.ToInt64())
                    overlay.attach(hwnd, close_callback=win.destroy, position_top_right=True)
            except Exception:
                pass

        webview.start(_on_started)
        return 0
    finally:
        overlay.stop()
        runtime.stop()

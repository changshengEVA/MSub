"""Auto-reconnecting thin client for the MSub Shell Gateway WebSocket."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from msub.gateway.websocket import WebSocketConnection, ws_connect_url

ActionHandler = Callable[[dict[str, Any]], Awaitable[None]]


class GatewayShellClient:
    """Connects a stateless peripheral shell to MSub's /ws/shell endpoint."""

    def __init__(
        self,
        gateway_url: str,
        channels: Mapping[str, str] | None = None,
        *,
        sensors: Mapping[str, str] | None = None,
        channel_meta: Mapping[str, Mapping[str, Any]] | None = None,
        self_identity: Mapping[str, Any] | None = None,
        modalities: Sequence[str] = ("text",),
        streaming_output: bool = False,
        shell_id: str | None = None,
        on_action_output: ActionHandler | None = None,
        on_interrupt_output: ActionHandler | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.gateway_url = str(gateway_url).strip()
        self._channels: dict[str, str] = {
            str(k).strip().lower(): str(v or "").strip()
            for k, v in (channels or {}).items()
            if str(k).strip()
        }
        self._sensors: dict[str, str] = {
            str(k).strip().lower(): str(v or "").strip()
            for k, v in (sensors or {}).items()
            if str(k).strip()
        }
        self._channel_meta: dict[str, dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (channel_meta or {}).items()
            if str(k).strip() and isinstance(v, Mapping)
        }
        self._self_identity: dict[str, Any] = (
            dict(self_identity) if isinstance(self_identity, Mapping) else {}
        )
        self._modalities: tuple[str, ...] = tuple(
            dict.fromkeys(str(m).strip().lower() for m in modalities if str(m).strip())
        ) or ("text",)
        self._streaming_output = bool(streaming_output)
        self._shell_id = str(shell_id).strip() if shell_id else None
        self._on_action_output = on_action_output
        self._on_interrupt_output = on_interrupt_output
        self._log = log

        self._conn: WebSocketConnection | None = None
        self._stop_event = asyncio.Event()
        self._req_seq = 0
        self._pending_reqs: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.connected_event = asyncio.Event()

    @property
    def is_connected(self) -> bool:
        return self._conn is not None and not self._conn.closed

    @property
    def channels(self) -> dict[str, str]:
        return dict(self._channels)

    @property
    def sensors(self) -> dict[str, str]:
        return dict(self._sensors)

    def _next_req_id(self) -> str:
        self._req_seq += 1
        return f"gw-{self._req_seq}"

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _build_register_frame(self, req_id: str) -> dict[str, Any]:
        frame: dict[str, Any] = {
            "type": "register",
            "channels": dict(self._channels),
            "modalities": list(self._modalities),
            "streaming_output": self._streaming_output,
            "req_id": req_id,
        }
        if self._sensors:
            frame["sensors"] = dict(self._sensors)
        if self._channel_meta:
            frame["channel_meta"] = {k: dict(v) for k, v in self._channel_meta.items()}
        if self._self_identity:
            frame["self_identity"] = dict(self._self_identity)
        if self._shell_id:
            frame["shell_id"] = self._shell_id
        return frame

    async def update_channels(
        self,
        channels: Mapping[str, str],
        *,
        sensors: Mapping[str, str] | None = None,
        channel_meta: Mapping[str, Mapping[str, Any]] | None = None,
        self_identity: Mapping[str, Any] | None = None,
    ) -> bool:
        """Update registered channel/sensor maps (and optional topology/identity) and re-register live."""
        self._channels = {
            str(k).strip().lower(): str(v or "").strip()
            for k, v in channels.items()
            if str(k).strip()
        }
        if sensors is not None:
            self._sensors = {
                str(k).strip().lower(): str(v or "").strip()
                for k, v in sensors.items()
                if str(k).strip()
            }
        if channel_meta is not None:
            self._channel_meta = {
                str(k).strip().lower(): dict(v)
                for k, v in channel_meta.items()
                if str(k).strip() and isinstance(v, Mapping)
            }
        if self_identity is not None:
            self._self_identity = dict(self_identity)
        conn = self._conn
        if conn is None or conn.closed or (not self._channels and not self._sensors):
            return False
        req_id = self._next_req_id()
        try:
            await conn.send_json(self._build_register_frame(req_id))
            return True
        except Exception:
            return False

    async def send_output_status(self, output_id: str, status: str, **extra: Any) -> bool:
        """Report delivery/playback status of a dispatched action_output back to the gateway."""
        clean_id = str(output_id or "").strip()
        clean_status = str(status or "").strip().lower()
        if not clean_id or not clean_status:
            return False
        conn = self._conn
        if conn is None or conn.closed:
            return False
        frame: dict[str, Any] = {
            "type": "output_status",
            "output_id": clean_id,
            "status": clean_status,
            "req_id": self._next_req_id(),
        }
        for key, value in extra.items():
            if value is not None:
                frame[key] = value
        try:
            await conn.send_json(frame)
            return True
        except Exception:
            return False

    async def send_sensory(
        self,
        payload: Mapping[str, Any],
        *,
        wait_ack: bool = False,
        timeout: float = 3.0,
    ) -> bool:
        """Forward a sensory event immediately to the brain (no debounce delay)."""
        conn = self._conn
        if conn is None or conn.closed:
            return False
        frame = dict(payload)
        frame["type"] = "sensory"
        req_id = str(frame.get("req_id") or self._next_req_id())
        frame["req_id"] = req_id
        if not wait_ack:
            try:
                await conn.send_json(frame)
                return True
            except Exception:
                return False
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending_reqs[req_id] = fut
        try:
            await conn.send_json(frame)
            resp = await asyncio.wait_for(fut, timeout=timeout)
            return bool(resp.get("ok"))
        except Exception:
            return False
        finally:
            self._pending_reqs.pop(req_id, None)

    async def send_frame(self, payload: Mapping[str, Any]) -> bool:
        conn = self._conn
        if conn is None or conn.closed:
            return False
        try:
            await conn.send_json(dict(payload))
            return True
        except Exception:
            return False

    def stop(self) -> None:
        self._stop_event.set()
        if self._conn is not None and not self._conn.closed:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._conn.close())
            except RuntimeError:
                pass

    async def close(self) -> None:
        self._stop_event.set()
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        self.connected_event.clear()
        for fut in self._pending_reqs.values():
            if not fut.done():
                fut.cancel()
        self._pending_reqs.clear()
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            self._bg_tasks.clear()

    async def _dispatch_frame(self, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type") or "").strip().lower()
        req_id = msg.get("req_id")
        if req_id is not None:
            fut = self._pending_reqs.pop(str(req_id), None)
            if fut is not None and not fut.done():
                fut.set_result(msg)

        if mtype == "action_output" and self._on_action_output is not None:
            self._spawn(self._safe_call(self._on_action_output, msg))
        elif mtype == "interrupt_output" and self._on_interrupt_output is not None:
            self._spawn(self._safe_call(self._on_interrupt_output, msg))

    async def _safe_call(self, handler: ActionHandler, msg: dict[str, Any]) -> None:
        try:
            await handler(msg)
        except Exception as exc:
            self._log(f"[shell] 回调处理异常：{type(exc).__name__}: {exc}")

    async def run_forever(self) -> None:
        """Maintain persistent Shell Gateway connection with exponential backoff."""
        backoff = 0.5
        while not self._stop_event.is_set():
            conn: WebSocketConnection | None = None
            try:
                conn = await ws_connect_url(self.gateway_url, timeout=8.0)
                self._conn = conn
                welcome = await asyncio.wait_for(conn.recv_json(), timeout=5.0)
                if not welcome:
                    raise ConnectionError("Gateway closed before welcome")
                if not self._shell_id and welcome.get("shell_id"):
                    self._shell_id = str(welcome["shell_id"])

                reg_id = self._next_req_id()
                await conn.send_json(self._build_register_frame(reg_id))

                registered = False
                while not conn.closed and not self._stop_event.is_set():
                    msg = await conn.recv_json()
                    if msg is None:
                        break
                    if not registered and msg.get("type") == "registered":
                        if not msg.get("ok"):
                            raise RuntimeError(f"Gateway register rejected: {msg.get('error')}")
                        registered = True
                        backoff = 0.5
                        self.connected_event.set()
                        parts: list[str] = []
                        if self._channels:
                            parts.append("通道：" + ", ".join(self._channels.keys()))
                        if self._sensors:
                            parts.append("感知：" + ", ".join(self._sensors.keys()))
                        summary = "，".join(parts) or "无"
                        self._log(f"[shell] 已接入大脑网关 {self.gateway_url}（{summary}）")
                        continue
                    await self._dispatch_frame(msg)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._log(f"[shell] 网关连接中断（{type(exc).__name__}: {exc}），{backoff:.1f}s 后重试…")
            finally:
                self.connected_event.clear()
                self._conn = None
                if conn is not None:
                    await conn.close()
            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(5.0, backoff * 2.0)

"""Zero-dependency asyncio HTTP/1.1 + SSE server for the MSub local lab."""
from __future__ import annotations

import asyncio
import json
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from msub.core.trace import TraceRecord
from msub.gateway import ShellGateway, is_websocket_upgrade
from msub.lab.session import LabSession
from msub.profiles import ProfileInUseError, ProfileManager, validate_env_name
from msub.lab.tracks import (
    delete_user_track,
    list_builtin_tracks,
    list_user_tracks,
    load_builtin_track,
    load_user_track,
    save_user_track,
    validate_track,
    validate_track_id,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_BODY_BYTES = 1024 * 1024
_STATUS_TEXT = {
    200: "OK",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
}


class LabServer:
    """Minimal HTTP/1.1 + Server-Sent Events server backed by asyncio.start_server."""

    def __init__(
        self,
        session: LabSession,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        profile_manager: ProfileManager | None = None,
    ) -> None:
        self.session = session
        self.host = host
        self.port = int(port)
        self.profile_manager = profile_manager
        self.gateway = ShellGateway(session)
        self._server: asyncio.AbstractServer | None = None
        self._sse_clients: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def bound_port(self) -> int:
        if self._server is not None and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        bport = self.bound_port
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        self.session.publish_endpoint(
            host=connect_host,
            port=bport,
            lab_url=f"http://{connect_host}:{bport}",
            gateway_url=f"ws://{connect_host}:{bport}/ws/shell",
        )

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        await self.gateway.close()
        self.session.close()
        for q in list(self._sse_clients):
            q.put_nowait({"type": "_close"})
        if self._server is not None:
            self._server.close()
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=2.0)
            except Exception:
                pass
            self._server = None

    async def _send_bytes(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        reason = _STATUS_TEXT.get(status, "OK")
        header = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(header)
        if body:
            writer.write(body)
        await writer.drain()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        await self._send_bytes(writer, status, "application/json; charset=utf-8", body)

    async def _read_request(
        self,
        reader: asyncio.StreamReader,
    ) -> tuple[str, str, dict[str, str], bytes] | None:
        req_line = await reader.readline()
        if not req_line:
            return None
        parts = req_line.decode("latin-1").strip().split(" ")
        if len(parts) < 2:
            return None
        method, raw_target = parts[0].upper(), parts[1]

        headers: dict[str, str] = {}
        while True:
            line = await reader.readline()
            if not line or line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("latin-1")
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        content_len = 0
        if "content-length" in headers:
            try:
                content_len = max(0, int(headers["content-length"]))
            except ValueError:
                content_len = 0
        if content_len > _MAX_BODY_BYTES:
            raise ValueError("Request body too large")
        body = await reader.readexactly(content_len) if content_len > 0 else b""
        return method, raw_target, headers, body

    async def _handle_sse(self, writer: asyncio.StreamWriter) -> None:
        header = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n"
            "X-Accel-Buffering: no\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(header)
        await writer.drain()

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._sse_clients.add(queue)

        def _on_trace(rec: TraceRecord) -> None:
            queue.put_nowait({"type": "trace", "record": rec.to_dict()})

        def _on_reset() -> None:
            queue.put_nowait({"type": "session_reset", "state": self.session.state_snapshot()})

        unsub_trace = self.session.subscribe_trace(_on_trace)
        unsub_reset = self.session.subscribe_reset(_on_reset)

        async def _write_event(payload: dict[str, Any]) -> None:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
            writer.write(f"data: {data}\n\n".encode("utf-8"))
            await writer.drain()

        async def _ticker() -> None:
            while True:
                await asyncio.sleep(0.25)
                queue.put_nowait(self.session.clock_payload())

        ticker_task = asyncio.create_task(_ticker())
        try:
            await _write_event({"type": "hello", "state": self.session.state_snapshot()})
            for rec in list(self.session.trace.records):
                await _write_event({"type": "trace", "record": rec.to_dict()})
            await _write_event(self.session.clock_payload())

            while True:
                msg = await queue.get()
                if msg.get("type") == "_close":
                    break
                await _write_event(msg)
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError):
            pass
        finally:
            ticker_task.cancel()
            try:
                await ticker_task
            except (asyncio.CancelledError, Exception):
                pass
            unsub_trace()
            unsub_reset()
            self._sse_clients.discard(queue)

    async def _handle_static(self, writer: asyncio.StreamWriter, rel_path: str) -> None:
        base = STATIC_DIR.resolve()
        target = (base / rel_path).resolve()
        if not str(target).startswith(str(base)):
            await self._send_bytes(writer, 403, "text/plain; charset=utf-8", b"Forbidden")
            return
        if not target.is_file():
            await self._send_bytes(writer, 404, "text/plain; charset=utf-8", b"Not Found")
            return
        if target.suffix.lower() == ".svg":
            ctype: str | None = "image/svg+xml"
        else:
            ctype, _ = mimetypes.guess_type(str(target))
        if ctype is None:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        await self._send_bytes(writer, 200, ctype, target.read_bytes())

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req = await self._read_request(reader)
            if req is None:
                return
            method, raw_target, headers, body = req
            path = urlsplit(raw_target).path

            if method == "GET" and path == "/ws/shell":
                if not is_websocket_upgrade(headers):
                    await self._send_json(writer, 400, {"ok": False, "error": "Expected WebSocket Upgrade"})
                    return
                await self.gateway.handle_upgrade(reader, writer, headers)
                return
            if method == "GET" and path == "/api/shells":
                await self._send_json(writer, 200, {"ok": True, "shells": self.gateway.snapshot()})
                return
            if method == "GET" and path == "/api/profiles":
                if self.profile_manager is None:
                    await self._send_json(
                        writer,
                        200,
                        {"ok": False, "enabled": False, "error": "未启用多档管理"},
                    )
                    return
                snap = self.session.state_snapshot()
                cur = str(snap.get("profile_name") or "")
                await self._send_json(
                    writer,
                    200,
                    {
                        "ok": True,
                        "enabled": True,
                        "current": cur,
                        "active": self.profile_manager.get_active_env(),
                        "profiles": [e.to_dict() for e in self.profile_manager.list_envs()],
                    },
                )
                return
            if method == "POST" and path == "/api/profiles":
                if self.profile_manager is None:
                    await self._send_json(writer, 200, {"ok": False, "error": "未启用多档管理"})
                    return
                try:
                    payload = json.loads(body.decode("utf-8")) if body else {}
                except ValueError:
                    await self._send_json(writer, 400, {"ok": False, "error": "Invalid JSON body"})
                    return
                if not isinstance(payload, dict):
                    await self._send_json(writer, 400, {"ok": False, "error": "Expected JSON object"})
                    return
                pm = self.profile_manager
                action = str(payload.get("action") or "").strip().lower()
                name = str(payload.get("name") or "").strip()
                set_active = bool(payload.get("set_active", True))
                try:
                    if action == "switch":
                        clean = validate_env_name(name)
                        if not pm.env_exists(clean):
                            raise FileNotFoundError(f"存档环境 '{clean}' 不存在")
                        info = pm.set_active_env(clean) if set_active else pm.get_env_info(clean)
                        self.session.switch_data_dir(info.path, profile_name=info.name)
                        await self._send_json(writer, 200, {"ok": True, "profile": info.to_dict()})
                        return
                    if action == "create":
                        src = str(payload.get("clone_from") or "").strip() or None
                        info = pm.create_env(name, clone_from=src)
                        if set_active:
                            info = pm.set_active_env(info.name)
                        self.session.switch_data_dir(info.path, profile_name=info.name)
                        await self._send_json(writer, 200, {"ok": True, "profile": info.to_dict()})
                        return
                    if action == "remove":
                        clean = validate_env_name(name)
                        cur = str(self.session.state_snapshot().get("profile_name") or "")
                        if clean == cur:
                            await self._send_json(
                                writer,
                                200,
                                {"ok": False, "error": "不能直接删除当前正在使用的档位，请先切换到其他档位"},
                            )
                            return
                        removed = pm.remove_env(clean)
                        if not removed:
                            await self._send_json(
                                writer,
                                200,
                                {"ok": False, "error": f"存档环境 '{clean}' 不存在"},
                            )
                            return
                        await self._send_json(writer, 200, {"ok": True, "active": pm.get_active_env()})
                        return
                    await self._send_json(writer, 200, {"ok": False, "error": f"未知档位操作：{action}"})
                    return
                except (ValueError, FileExistsError, FileNotFoundError, ProfileInUseError) as exc:
                    await self._send_json(writer, 200, {"ok": False, "error": str(exc)})
                    return
            if method == "GET" and path == "/":
                await self._handle_static(writer, "index.html")
                return
            if method == "GET" and path == "/editor":
                await self._handle_static(writer, "editor.html")
                return
            if method == "GET" and path in ("/favicon.ico", "/favicon.svg"):
                await self._handle_static(writer, "favicon.svg")
                return
            if method == "GET" and path.startswith("/static/"):
                await self._handle_static(writer, path[len("/static/") :])
                return
            if method == "GET" and path == "/api/state":
                await self._send_json(writer, 200, self.session.state_snapshot())
                return
            if method == "GET" and path == "/api/tracks":
                await self._send_json(
                    writer,
                    200,
                    {
                        "builtin": list_builtin_tracks(),
                        "user": list_user_tracks(self.session.user_tracks_dir),
                    },
                )
                return
            if method == "GET" and path.startswith("/api/tracks/builtin/"):
                tid = path[len("/api/tracks/builtin/") :]
                try:
                    validate_track_id(tid)
                    data = load_builtin_track(tid)
                except ValueError as exc:
                    await self._send_json(writer, 400, {"ok": False, "error": str(exc)})
                    return
                except FileNotFoundError:
                    await self._send_json(writer, 404, {"ok": False, "error": "Builtin track not found"})
                    return
                await self._send_json(writer, 200, data)
                return
            if method == "GET" and path.startswith("/api/tracks/user/"):
                tid = path[len("/api/tracks/user/") :]
                try:
                    validate_track_id(tid)
                    data = load_user_track(self.session.user_tracks_dir, tid)
                except ValueError as exc:
                    await self._send_json(writer, 400, {"ok": False, "error": str(exc)})
                    return
                except FileNotFoundError:
                    await self._send_json(writer, 404, {"ok": False, "error": "User track not found"})
                    return
                await self._send_json(writer, 200, data)
                return
            if method == "POST" and path == "/api/tracks":
                try:
                    payload = json.loads(body.decode("utf-8")) if body else {}
                except ValueError:
                    await self._send_json(writer, 400, {"ok": False, "error": "Invalid JSON body"})
                    return
                if not isinstance(payload, dict) or not isinstance(payload.get("track"), dict):
                    await self._send_json(writer, 400, {"ok": False, "error": "Expected {id?, track}"})
                    return
                normalized, errors = validate_track(payload["track"])
                if errors:
                    await self._send_json(writer, 400, {"ok": False, "error": errors[0], "errors": errors})
                    return
                raw_id = payload.get("id")
                try:
                    saved_id = save_user_track(
                        self.session.user_tracks_dir,
                        str(raw_id) if raw_id is not None else None,
                        normalized,
                    )
                except ValueError as exc:
                    await self._send_json(writer, 400, {"ok": False, "error": str(exc)})
                    return
                await self._send_json(writer, 200, {"ok": True, "id": saved_id, "track": normalized})
                return
            if method == "DELETE" and path.startswith("/api/tracks/user/"):
                tid = path[len("/api/tracks/user/") :]
                try:
                    validate_track_id(tid)
                    deleted = delete_user_track(self.session.user_tracks_dir, tid)
                except ValueError as exc:
                    await self._send_json(writer, 400, {"ok": False, "error": str(exc)})
                    return
                if not deleted:
                    await self._send_json(writer, 404, {"ok": False, "error": "User track not found"})
                    return
                await self._send_json(writer, 200, {"ok": True, "id": tid})
                return
            if method == "GET" and path == "/api/events":
                await self._handle_sse(writer)
                return
            if method == "GET" and path == "/api/trace.jsonl":
                sink_path = self.session.trace.sink_path
                if sink_path is not None and sink_path.is_file():
                    await self._send_bytes(
                        writer,
                        200,
                        "application/x-ndjson; charset=utf-8",
                        sink_path.read_bytes(),
                    )
                else:
                    lines = "\n".join(
                        json.dumps(r.to_dict(), ensure_ascii=False)
                        for r in self.session.trace.records
                    )
                    await self._send_bytes(
                        writer,
                        200,
                        "application/x-ndjson; charset=utf-8",
                        (lines + ("\n" if lines else "")).encode("utf-8"),
                    )
                return
            if method == "POST" and path == "/api/command":
                try:
                    cmd = json.loads(body.decode("utf-8")) if body else {}
                except ValueError:
                    await self._send_json(writer, 400, {"ok": False, "error": "Invalid JSON body"})
                    return
                if not isinstance(cmd, dict):
                    await self._send_json(writer, 400, {"ok": False, "error": "Command must be a JSON object"})
                    return
                result = self.session.handle_command(cmd)
                status = 200 if result.get("ok") else 400
                await self._send_json(writer, status, result)
                return

            await self._send_bytes(writer, 404, "text/plain; charset=utf-8", b"Not Found")
        except ValueError as exc:
            await self._send_json(writer, 400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            try:
                await self._send_json(writer, 500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

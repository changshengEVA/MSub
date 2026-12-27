"""Zero-dependency RFC 6455 WebSocket implementation built on asyncio streams."""
from __future__ import annotations

import asyncio
import base64
from collections.abc import Mapping
import hashlib
import json
import os
import ssl
import struct
from typing import Any
from urllib.parse import urlsplit

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_FRAME_BYTES = 4 * 1024 * 1024

OPCODE_CONT = 0x0
OPCODE_TEXT = 0x1
OPCODE_BINARY = 0x2
OPCODE_CLOSE = 0x8
OPCODE_PING = 0x9
OPCODE_PONG = 0xA


def compute_accept_key(sec_websocket_key: str) -> str:
    """Compute RFC 6455 Sec-WebSocket-Accept header value."""
    raw = (sec_websocket_key.strip() + WS_GUID).encode("ascii")
    return base64.b64encode(hashlib.sha1(raw).digest()).decode("ascii")


def is_websocket_upgrade(headers: Mapping[str, str]) -> bool:
    """Return True when HTTP request headers represent a valid WebSocket upgrade."""
    upgrade = str(headers.get("upgrade", "")).lower()
    connection = str(headers.get("connection", "")).lower()
    key = str(headers.get("sec-websocket-key", "")).strip()
    return upgrade == "websocket" and "upgrade" in connection and bool(key)


def _apply_mask(data: bytes, mask_key: bytes) -> bytes:
    if not data:
        return b""
    out = bytearray(len(data))
    for i, b in enumerate(data):
        out[i] = b ^ mask_key[i & 3]
    return bytes(out)


class WebSocketError(RuntimeError):
    """Protocol or framing error on a WebSocket connection."""


class WebSocketConnection:
    """Async RFC 6455 WebSocket connection supporting both server and client modes."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        is_client: bool = False,
        max_frame_bytes: int = _MAX_FRAME_BYTES,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._is_client = bool(is_client)
        self._max_frame_bytes = max(1024, int(max_frame_bytes))
        self._write_lock = asyncio.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    async def accept_handshake(self, headers: Mapping[str, str]) -> None:
        """Complete server-side RFC 6455 HTTP 101 Switching Protocols handshake."""
        key = str(headers.get("sec-websocket-key", "")).strip()
        if not key:
            raise WebSocketError("Missing Sec-WebSocket-Key header")
        accept = compute_accept_key(key)
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        ).encode("ascii")
        async with self._write_lock:
            self._writer.write(resp)
            await self._writer.drain()

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed:
            return
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        length = len(payload)
        mask_bit = 0x80 if self._is_client else 0x00
        if length < 126:
            header.append(mask_bit | length)
        elif length < 65536:
            header.append(mask_bit | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(mask_bit | 127)
            header.extend(struct.pack("!Q", length))

        if self._is_client:
            mask_key = os.urandom(4)
            header.extend(mask_key)
            body = _apply_mask(payload, mask_key)
        else:
            body = payload

        async with self._write_lock:
            if self._closed:
                return
            self._writer.write(bytes(header) + body)
            await self._writer.drain()

    async def send_text(self, text: str) -> None:
        await self._send_frame(OPCODE_TEXT, str(text).encode("utf-8"))

    async def send_json(self, obj: Any) -> None:
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False)
        await self.send_text(data)

    async def send_ping(self, payload: bytes = b"") -> None:
        await self._send_frame(OPCODE_PING, payload[:125])

    async def send_pong(self, payload: bytes = b"") -> None:
        await self._send_frame(OPCODE_PONG, payload[:125])

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self._closed:
            return
        reason_bytes = reason.encode("utf-8")[:123]
        payload = struct.pack("!H", int(code)) + reason_bytes
        try:
            await self._send_frame(OPCODE_CLOSE, payload)
        except Exception:
            pass
        self._closed = True
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except Exception:
            pass

    async def _read_single_frame(self) -> tuple[bool, int, bytes] | None:
        try:
            hdr = await self._reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError):
            return None
        b0, b1 = hdr[0], hdr[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F

        try:
            if length == 126:
                ext = await self._reader.readexactly(2)
                length = struct.unpack("!H", ext)[0]
            elif length == 127:
                ext = await self._reader.readexactly(8)
                length = struct.unpack("!Q", ext)[0]

            if length > self._max_frame_bytes:
                raise WebSocketError(f"Frame exceeds maximum size ({length} > {self._max_frame_bytes})")

            mask_key = await self._reader.readexactly(4) if masked else b""
            payload = await self._reader.readexactly(length) if length > 0 else b""
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError):
            return None

        if masked:
            payload = _apply_mask(payload, mask_key)
        return fin, opcode, payload

    async def recv_text(self) -> str | None:
        """Read next complete UTF-8 text message, handling PING/PONG/CLOSE transparently."""
        frag_opcode: int | None = None
        frag_parts: list[bytes] = []

        while not self._closed:
            frame = await self._read_single_frame()
            if frame is None:
                self._closed = True
                return None
            fin, opcode, payload = frame

            if opcode == OPCODE_CLOSE:
                if not self._closed:
                    try:
                        await self._send_frame(OPCODE_CLOSE, payload[:125])
                    except Exception:
                        pass
                self._closed = True
                try:
                    self._writer.close()
                    await self._writer.wait_closed()
                except Exception:
                    pass
                return None

            if opcode == OPCODE_PING:
                try:
                    await self.send_pong(payload)
                except Exception:
                    self._closed = True
                    return None
                continue

            if opcode == OPCODE_PONG:
                continue

            if opcode in (OPCODE_TEXT, OPCODE_BINARY):
                if fin:
                    if opcode == OPCODE_BINARY:
                        raise WebSocketError("Binary WebSocket frames are not supported by Shell Gateway")
                    return payload.decode("utf-8", errors="replace")
                frag_opcode = opcode
                frag_parts = [payload]
                continue

            if opcode == OPCODE_CONT:
                if frag_opcode is None:
                    raise WebSocketError("Unexpected continuation frame")
                frag_parts.append(payload)
                total_len = sum(len(p) for p in frag_parts)
                if total_len > self._max_frame_bytes:
                    raise WebSocketError("Fragmented message exceeds maximum size")
                if fin:
                    full = b"".join(frag_parts)
                    op = frag_opcode
                    frag_opcode = None
                    frag_parts = []
                    if op == OPCODE_BINARY:
                        raise WebSocketError("Binary WebSocket frames are not supported by Shell Gateway")
                    return full.decode("utf-8", errors="replace")
                continue

            raise WebSocketError(f"Unsupported WebSocket opcode: {opcode}")

        return None

    async def recv_json(self) -> dict[str, Any] | None:
        raw = await self.recv_text()
        if raw is None:
            return None
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise WebSocketError("Expected JSON object frame")
        return obj


async def ws_connect(
    host: str,
    port: int,
    path: str = "/ws/shell",
    *,
    extra_headers: Mapping[str, str] | None = None,
    ssl_context: Any = None,
    timeout: float = 5.0,
) -> WebSocketConnection:
    """Open a minimal RFC 6455 client WebSocket connection (stdlib only)."""
    if ssl_context is not None:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, int(port), ssl=ssl_context, server_hostname=host),
            timeout=timeout,
        )
    else:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, int(port)),
            timeout=timeout,
        )
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = compute_accept_key(key)
    norm_path = path if path.startswith("/") else "/" + path
    header_lines = [
        f"GET {norm_path} HTTP/1.1",
        f"Host: {host}:{int(port)}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            hk = str(k)
            hv = str(v)
            if "\r" in hk or "\n" in hk or "\r" in hv or "\n" in hv:
                writer.close()
                await writer.wait_closed()
                raise WebSocketError("Invalid control character in WebSocket header")
            header_lines.append(f"{hk}: {hv}")
    req = ("\r\n".join(header_lines) + "\r\n\r\n").encode("ascii")
    writer.write(req)
    await writer.drain()

    status_line = (await asyncio.wait_for(reader.readline(), timeout=timeout)).decode("latin-1").strip()
    if " 101 " not in status_line:
        writer.close()
        await writer.wait_closed()
        raise WebSocketError(f"WebSocket handshake failed: {status_line}")

    headers: dict[str, str] = {}
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not line or line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("latin-1")
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    got_accept = headers.get("sec-websocket-accept", "")
    if got_accept != expected_accept:
        writer.close()
        await writer.wait_closed()
        raise WebSocketError("Invalid Sec-WebSocket-Accept from server")

    return WebSocketConnection(reader, writer, is_client=True)


async def ws_connect_url(
    url: str,
    *,
    extra_headers: Mapping[str, str] | None = None,
    timeout: float = 5.0,
) -> WebSocketConnection:
    """Connect to a ws:// or wss:// URL with optional extra HTTP upgrade headers."""
    parsed = urlsplit(str(url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("ws", "wss") or not parsed.hostname:
        raise WebSocketError(f"Invalid WebSocket URL: {url!r}")
    port = parsed.port or (443 if scheme == "wss" else 80)
    target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    ssl_ctx = ssl.create_default_context() if scheme == "wss" else None
    return await ws_connect(
        parsed.hostname,
        port,
        target,
        extra_headers=extra_headers,
        ssl_context=ssl_ctx,
        timeout=timeout,
    )

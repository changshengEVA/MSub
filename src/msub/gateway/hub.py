"""ShellGateway: bidirectional WebSocket hub connecting thin peripheral shells to MSub."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import re
from typing import TYPE_CHECKING, Any
import uuid

from msub.core.trace import TraceRecord
from msub.gateway.websocket import WebSocketConnection, WebSocketError

if TYPE_CHECKING:
    from msub.lab.session import LabSession

_CHANNEL_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
_VALID_STIMULUS_KINDS = frozenset({"dialog", "env", "work", "tool", "system", "other"})
_MAX_TRACKED_IDS = 512


def validate_channel_id(raw: str) -> str:
    clean = str(raw or "").strip().lower()
    if not clean or not _CHANNEL_RE.match(clean):
        raise ValueError(
            f"Invalid channel id '{raw}': expected 1-32 chars matching [a-z0-9][a-z0-9_.-]*"
        )
    return clean


@dataclass
class _ShellClient:
    shell_id: str
    conn: WebSocketConnection
    channels: dict[str, str] = field(default_factory=dict)
    sensors: dict[str, str] = field(default_factory=dict)
    channel_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    self_identity: dict[str, Any] = field(default_factory=dict)
    modalities: tuple[str, ...] = ("text",)
    streaming_output: bool = False
    registered: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def channel(self) -> str | None:
        return next(iter(self.channels), None)

    @property
    def description(self) -> str:
        ch = self.channel
        return self.channels.get(ch, "") if ch is not None else ""

    def public(self) -> dict[str, Any]:
        return {
            "shell_id": self.shell_id,
            "channel": self.channel,
            "channels": dict(self.channels),
            "sensors": dict(self.sensors),
            "channel_meta": {k: dict(v) for k, v in self.channel_meta.items()},
            "self_identity": dict(self.self_identity),
            "description": self.description,
            "modalities": list(self.modalities),
            "streaming_output": self.streaming_output,
        }


class ShellGateway:
    """Routes sensory frames from connected shells into peer subsystems and delivers volitions."""

    def __init__(self, session: LabSession) -> None:
        self.session = session
        self._clients: dict[str, _ShellClient] = {}
        self._by_channel: dict[str, list[str]] = {}
        self._in_flight_outputs: dict[str, str] = {}  # output_id -> channel
        self._output_routes: OrderedDict[str, tuple[str, str]] = OrderedDict()  # output_id -> (channel, focus_id)
        self._obstacle_signal_ids: set[str] = set()
        self._local_dialog_ids: set[str] = set()
        self._focus_reply_map: dict[str, str] = {}  # reasoning signal_id -> reply_to focus_id
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._unsub_action = self.session.subscribe_action_output(self._on_action_output)
        self._unsub_trace = self.session.subscribe_trace(self._on_trace)
        self._unsub_reset = self.session.subscribe_reset(self._on_reset)

    @property
    def has_registered_shells(self) -> bool:
        return bool(self._by_channel)

    @property
    def online_channels(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for ch, sids in sorted(self._by_channel.items()):
            desc = ""
            for sid in sids:
                cli = self._clients.get(sid)
                if cli is not None:
                    cand = cli.channels.get(ch, "")
                    if cand:
                        desc = cand
                        break
            out[ch] = desc
        return out

    @property
    def online_sensors(self) -> dict[str, str]:
        out: dict[str, str] = {}
        local_s = getattr(self.session, "local_sensors", None)
        if isinstance(local_s, Mapping):
            for sid, desc in local_s.items():
                out[str(sid)] = str(desc)
        for cli in self._clients.values():
            if not cli.registered or not cli.sensors:
                continue
            for sid, desc in cli.sensors.items():
                if sid not in out or (not out[sid] and desc):
                    out[sid] = desc
        return dict(sorted(out.items()))

    @property
    def reality_state(self) -> dict[str, Any]:
        """Aggregated objective sensory modalities, channel topologies, sensors, and shell identities."""
        registered = [
            cli for cli in self._clients.values()
            if cli.registered and (cli.channels or cli.sensors)
        ]
        local_mods = tuple(getattr(self.session, "local_modalities", ()) or ())
        sensors = self.online_sensors
        if not registered and not sensors and not local_mods:
            return {}
        modalities: list[str] = []
        seen_mod: set[str] = set()
        channel_meta: dict[str, dict[str, Any]] = {}
        identities: list[dict[str, Any]] = []
        for cli in registered:
            for mod in cli.modalities:
                clean_mod = str(mod or "").strip().lower()
                if clean_mod and clean_mod not in seen_mod:
                    seen_mod.add(clean_mod)
                    modalities.append(clean_mod)
            for ch, meta in cli.channel_meta.items():
                if ch in cli.channels and ch not in channel_meta and isinstance(meta, Mapping):
                    channel_meta[ch] = dict(meta)
            if cli.self_identity:
                identities.append(dict(cli.self_identity))
        for mod in local_mods:
            clean_mod = str(mod or "").strip().lower()
            if clean_mod and clean_mod not in seen_mod:
                seen_mod.add(clean_mod)
                modalities.append(clean_mod)
        state: dict[str, Any] = {
            "modalities": modalities,
            "channels": self.online_channels,
            "channel_meta": channel_meta,
            "identities": identities,
        }
        if sensors:
            state["sensors"] = sensors
        return state

    def snapshot(self) -> dict[str, Any]:
        registered = [
            cli.public()
            for cli in self._clients.values()
            if cli.registered and (cli.channel is not None or bool(cli.sensors))
        ]
        return {
            "count": len(registered),
            "channels": self.online_channels,
            "sensors": self.online_sensors,
            "clients": registered,
            "in_flight_outputs": dict(self._in_flight_outputs),
            "reality_state": self.reality_state,
        }

    def _spawn(self, coro: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(coro)
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    def _sync_channels_to_session(self) -> None:
        self.session.set_available_channels(self.online_channels, reality_state=self.reality_state)

    def _remember_id(self, bucket: set[str], sid: str) -> None:
        if len(bucket) >= _MAX_TRACKED_IDS:
            bucket.pop()
        bucket.add(sid)

    def _remember_output_route(self, output_id: str, channel: str, focus_id: str) -> None:
        if not output_id:
            return
        self._output_routes[output_id] = (channel, focus_id)
        self._output_routes.move_to_end(output_id)
        while len(self._output_routes) > _MAX_TRACKED_IDS:
            self._output_routes.popitem(last=False)

    def _on_reset(self) -> None:
        self._in_flight_outputs.clear()
        self._output_routes.clear()
        self._obstacle_signal_ids.clear()
        self._local_dialog_ids.clear()
        self._focus_reply_map.clear()
        self._sync_channels_to_session()

    def _on_trace(self, rec: TraceRecord) -> None:
        ev = rec.event_type
        data = rec.data if isinstance(rec.data, dict) else {}

        if ev == "SIGNAL_EMITTED":
            sid = str(data.get("signal_id") or "")
            kind = str(data.get("kind") or "")
            payload = data.get("payload") if isinstance(data.get("payload"), dict) else {}
            if kind == "sensory_onset":
                stim_kind = str(payload.get("stimulus_kind") or "")
                origin = str(payload.get("origin") or "").strip()
                if stim_kind == "dialog" and not origin and sid:
                    self._remember_id(self._local_dialog_ids, sid)
            elif kind in ("thought", "volition") and sid:
                reply_to = str(payload.get("reply_to") or "").strip()
                if reply_to:
                    if len(self._focus_reply_map) >= _MAX_TRACKED_IDS:
                        self._focus_reply_map.pop(next(iter(self._focus_reply_map)))
                    self._focus_reply_map[sid] = reply_to
            return

        if ev == "STREAM_INTERRUPTED":
            if not self._in_flight_outputs:
                return
            focus_id = str(data.get("focus_id") or "")
            targets: list[tuple[str, str]] = []
            for oid, ch in list(self._in_flight_outputs.items()):
                targets.append((oid, ch))
            for oid, ch in targets:
                self._send_interrupt(ch, oid, reason="stream_interrupted", focus_id=focus_id)

    def _send_interrupt(
        self,
        channel: str,
        output_id: str,
        *,
        reason: str,
        focus_id: str = "",
    ) -> None:
        frame = {
            "type": "interrupt_output",
            "output_id": output_id,
            "channel": channel,
            "reason": reason,
            "focus_id": focus_id,
            "timestamp_ms": self.session.clock.now_ms(),
        }
        self._spawn(self._broadcast_to_channel(channel, frame))

    async def _broadcast_to_channel(self, channel: str, payload: dict[str, Any]) -> int:
        sids = list(self._by_channel.get(channel, ()))
        sent = 0
        for sid in sids:
            cli = self._clients.get(sid)
            if cli is None or cli.conn.closed:
                continue
            try:
                await cli.conn.send_json(payload)
                sent += 1
            except Exception:
                pass
        return sent

    async def _broadcast_all(self, payload: dict[str, Any]) -> None:
        for cli in list(self._clients.values()):
            if not cli.registered or cli.conn.closed:
                continue
            try:
                await cli.conn.send_json(payload)
            except Exception:
                pass

    def _on_action_output(self, text: str, meta: dict[str, Any]) -> None:
        # Tool calls are executed inside ActionSubsystem directly.
        if meta.get("tool"):
            return
        # Pure local mode (no external shells connected): bare <volition> works locally as before.
        if not self.has_registered_shells:
            return

        output_id = str(meta.get("output_id") or "").strip()
        target_channel = str(meta.get("channel") or "").strip().lower() or None
        focus_id = str(meta.get("focus_id") or "").strip()
        reply_to = str(meta.get("reply_to") or "").strip() or self._focus_reply_map.get(focus_id, "")

        # Keep local Lab/DesktopChat dialog replies working cleanly even when external shells are attached.
        if target_channel is None and reply_to in self._local_dialog_ids:
            return

        if target_channel is not None and target_channel in self._by_channel:
            sids = self._by_channel.get(target_channel, ())
            has_streaming = any(
                (cli := self._clients.get(sid)) is not None and cli.streaming_output
                for sid in sids
            )
            if has_streaming and output_id:
                self.session.action.hold_speech_output(output_id)
                self._in_flight_outputs[output_id] = target_channel
            if output_id:
                self._remember_output_route(output_id, target_channel, focus_id)

            frame = {
                "type": "action_output",
                "output_id": output_id,
                "channel": target_channel,
                "text": text,
                "emotion": meta.get("emotion"),
                "focus_id": focus_id,
                "broadcast_id": meta.get("broadcast_id"),
                "timestamp_ms": self.session.clock.now_ms(),
            }
            self._spawn(self._broadcast_to_channel(target_channel, frame))
            return

        # Delivery blocked (offline or missing channel): never guess; report honestly via sensory feedback.
        online_str = ", ".join(sorted(self._by_channel.keys()))
        if target_channel is not None:
            reason = f'目标通道 "{target_channel}" 当前未在线（当前在线通道：{online_str}）'
        else:
            reason = f'未在 <volition channel="..."> 中指定目标外显通道（当前在线通道：{online_str}）'

        if output_id:
            self.session.action.fail_speech_output(output_id, reason)

        # Loop guard: do not re-emit another delivery error when replying to a previous delivery error.
        if reply_to in self._obstacle_signal_ids:
            return
        obs_env = self.session.text_sensory.ingest(
            f"（系统反馈）外显消息未送达：{reason}。",
            stimulus_kind="system",
            extra_payload={"delivery_error": True, "failed_output_id": output_id},
        )
        self._remember_id(self._obstacle_signal_ids, obs_env.signal_id)

    def _register_client(self, cli: _ShellClient, msg: dict[str, Any]) -> dict[str, Any]:
        new_sensors: dict[str, str] = {}
        raw_sensors = msg.get("sensors")
        if isinstance(raw_sensors, Mapping):
            for k, v in raw_sensors.items():
                sid = validate_channel_id(str(k or ""))
                new_sensors[sid] = str(v or "").strip()

        new_channels: dict[str, str] = {}
        raw_channels = msg.get("channels")
        if isinstance(raw_channels, Mapping):
            for k, v in raw_channels.items():
                cid = validate_channel_id(str(k or ""))
                new_channels[cid] = str(v or "").strip()
        elif msg.get("channel") is not None and str(msg.get("channel") or "").strip():
            cid = validate_channel_id(str(msg.get("channel") or ""))
            new_channels[cid] = str(msg.get("description") or "").strip()
        elif not new_sensors:
            validate_channel_id("")

        if not new_channels and not new_sensors:
            raise ValueError("register requires at least one channel or sensor")

        req_shell_id = str(msg.get("shell_id") or "").strip()
        if req_shell_id and req_shell_id != cli.shell_id:
            if req_shell_id not in self._clients:
                old_id = cli.shell_id
                self._clients.pop(old_id, None)
                cli.shell_id = req_shell_id
                self._clients[cli.shell_id] = cli
                # Update existing channel bucket references to the new shell_id.
                for ch_bucket in self._by_channel.values():
                    for idx, val in enumerate(ch_bucket):
                        if val == old_id:
                            ch_bucket[idx] = cli.shell_id

        # Detach any previously bound channels removed by this registration.
        removed = [ch for ch in list(cli.channels.keys()) if ch not in new_channels]
        for ch in removed:
            self._remove_from_channel_bucket(cli.shell_id, ch)

        cli.channels = new_channels
        cli.sensors = new_sensors
        raw_ch_meta = msg.get("channel_meta")
        new_ch_meta: dict[str, dict[str, Any]] = {}
        if isinstance(raw_ch_meta, Mapping):
            for k, v in raw_ch_meta.items():
                if not isinstance(v, Mapping):
                    continue
                try:
                    cid = validate_channel_id(str(k or ""))
                except ValueError:
                    continue
                if cid in new_channels:
                    new_ch_meta[cid] = dict(v)
        cli.channel_meta = new_ch_meta
        raw_ident = msg.get("self_identity")
        cli.self_identity = dict(raw_ident) if isinstance(raw_ident, Mapping) else {}
        raw_mods = msg.get("modalities")
        if isinstance(raw_mods, list) and raw_mods:
            mods = tuple(dict.fromkeys(str(m).strip().lower() for m in raw_mods if str(m).strip()))
            cli.modalities = mods or ("text",)
        cli.streaming_output = bool(msg.get("streaming_output", False))
        cli.registered = True

        for ch in new_channels:
            bucket = self._by_channel.setdefault(ch, [])
            if cli.shell_id not in bucket:
                bucket.append(cli.shell_id)

        self._sync_channels_to_session()
        summary_parts: list[str] = []
        if new_channels:
            summary_parts.append(", ".join(new_channels.keys()))
        if new_sensors:
            summary_parts.append("感知:" + ", ".join(new_sensors.keys()))
        ch_summary = " | ".join(summary_parts)
        self.session.trace.record(
            "NOTE",
            self.session.clock.now_ms(),
            {"message": f"外设壳已接入：{ch_summary}（shell={cli.shell_id}）"},
        )
        return {
            "type": "registered",
            "ok": True,
            "shell_id": cli.shell_id,
            "channel": cli.channel,
            "channels": dict(cli.channels),
            "sensors": dict(cli.sensors),
            "session_id": self.session.state_snapshot().get("session_id"),
            "profile_name": self.session.state_snapshot().get("profile_name"),
            "online_channels": self.online_channels,
            "online_sensors": self.online_sensors,
        }

    def _remove_from_channel_bucket(self, shell_id: str, channel: str) -> None:
        bucket = self._by_channel.get(channel)
        if bucket is not None:
            try:
                bucket.remove(shell_id)
            except ValueError:
                pass
            if not bucket:
                self._by_channel.pop(channel, None)
                # Clear stale in-flight outputs belonging to the now-offline channel.
                for oid, ch in list(self._in_flight_outputs.items()):
                    if ch == channel:
                        self._in_flight_outputs.pop(oid, None)

    def _detach_from_channel(self, cli: _ShellClient) -> None:
        for ch in list(cli.channels.keys()):
            self._remove_from_channel_bucket(cli.shell_id, ch)
        cli.channels.clear()

    def _unregister_client(self, cli: _ShellClient) -> None:
        was_registered = cli.registered and bool(cli.channels or cli.sensors)
        prev_names = ", ".join([*cli.channels.keys(), *cli.sensors.keys()])
        self._detach_from_channel(cli)
        cli.sensors.clear()
        self._clients.pop(cli.shell_id, None)
        if was_registered:
            self._sync_channels_to_session()
            self.session.trace.record(
                "NOTE",
                self.session.clock.now_ms(),
                {"message": f"外设壳已断开：{prev_names}（shell={cli.shell_id}）"},
            )
            self._spawn(
                self._broadcast_all({"type": "channels_updated", "online_channels": self.online_channels})
            )

    def _handle_message(self, cli: _ShellClient, msg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        msg_type = str(msg.get("type") or "").strip().lower()
        req_id = msg.get("req_id")

        def _reply(payload: dict[str, Any]) -> dict[str, Any]:
            if req_id is not None:
                payload["req_id"] = req_id
            return payload

        if msg_type == "ping":
            return _reply({"type": "pong", "now_ms": self.session.clock.now_ms()}), False

        if msg_type == "register":
            try:
                resp = self._register_client(cli, msg)
                return _reply(resp), True
            except ValueError as exc:
                return _reply({"type": "registered", "ok": False, "error": str(exc)}), False

        if msg_type == "percept_activity":
            origin = str(msg.get("origin") or cli.channel or "").strip().lower()
            activity = str(msg.get("activity") or "speech_start").strip().lower()
            interrupted: list[str] = []
            if origin:
                for oid, ch in list(self._in_flight_outputs.items()):
                    if ch == origin:
                        self._send_interrupt(ch, oid, reason=f"percept_activity:{activity}")
                        interrupted.append(oid)
            return _reply({"type": "ack", "ok": True, "interrupted_outputs": interrupted}), False

        if msg_type == "sensory":
            raw_origin = msg.get("origin") or cli.channel or next(iter(cli.sensors), None)
            if not raw_origin:
                return _reply({"type": "ack", "ok": False, "error": "请先 register 或在消息中提供 origin"}), False
            try:
                origin = validate_channel_id(str(raw_origin))
            except ValueError as exc:
                return _reply({"type": "ack", "ok": False, "error": str(exc)}), False

            modality = str(msg.get("modality") or "text").strip().lower()
            text = str(msg.get("text") or "").strip()
            if not text:
                return _reply({"type": "ack", "ok": False, "error": "text 不能为空"}), False

            stim_kind = str(msg.get("stimulus_kind") or msg.get("channel") or "dialog").strip().lower()
            if stim_kind not in _VALID_STIMULUS_KINDS:
                stim_kind = "other"

            u0_raw = msg.get("u0")
            u0 = float(u0_raw) if isinstance(u0_raw, (int, float)) else None
            p0_raw = msg.get("p0")
            p0 = float(p0_raw) if isinstance(p0_raw, (int, float)) else None
            tau_raw = msg.get("tau_p_ms")
            tau_p_ms = float(tau_raw) if isinstance(tau_raw, (int, float)) else None
            extra = dict(msg["meta"]) if isinstance(msg.get("meta"), Mapping) else None

            # Physical barge-in: if this channel currently has in-flight speech, request stop immediately.
            if stim_kind == "dialog" or (u0 is not None and u0 >= 0.70):
                for oid, ch in list(self._in_flight_outputs.items()):
                    if ch == origin:
                        self._send_interrupt(ch, oid, reason="sensory_barge_in")

            if modality == "text":
                percept_id = str(msg.get("percept_id") or "").strip() or None
                coalesce = bool(msg.get("coalesce", False))
                env = self.session.text_sensory.ingest(
                    text,
                    stimulus_kind=stim_kind,
                    origin=origin,
                    u0=u0,
                    p0=0.9 if p0 is None else p0,
                    tau_p_ms=tau_p_ms,
                    percept_id=percept_id,
                    coalesce=coalesce,
                    extra_payload=extra,
                )
            elif modality == "audio":
                emotion_hint = str(msg.get("emotion_hint") or "").strip() or None
                env = self.session.auditory_sensory.ingest(
                    text,
                    stimulus_kind=stim_kind,
                    origin=origin,
                    emotion_hint=emotion_hint,
                    u0=0.85 if u0 is None else u0,
                    p0=0.90 if p0 is None else p0,
                    tau_p_ms=6000.0 if tau_p_ms is None else tau_p_ms,
                    extra_payload=extra,
                )
            elif modality == "vision":
                env = self.session.visual_sensory.ingest(
                    text,
                    stimulus_kind=stim_kind if ("stimulus_kind" in msg or "channel" in msg) else "env",
                    origin=origin,
                    u0=0.72 if u0 is None else u0,
                    p0=0.88 if p0 is None else p0,
                    tau_p_ms=6000.0 if tau_p_ms is None else tau_p_ms,
                    extra_payload=extra,
                )
            else:
                return _reply({"type": "ack", "ok": False, "error": f"不支持的感官模态：{modality}"}), False

            if stim_kind == "system":
                self._remember_id(self._obstacle_signal_ids, env.signal_id)
            return _reply({"type": "ack", "ok": True, "signal_id": env.signal_id}), False

        if msg_type == "output_status":
            output_id = str(msg.get("output_id") or "").strip()
            status = str(msg.get("status") or "").strip().lower()
            if not output_id:
                return _reply({"type": "ack", "ok": False, "error": "缺少 output_id"}), False
            if status in ("playing", "started"):
                ok = self.session.action.hold_speech_output(output_id)
                ch = cli.channel or self._in_flight_outputs.get(output_id)
                if ok and ch:
                    self._in_flight_outputs[output_id] = ch
                return _reply({"type": "ack", "ok": ok, "output_id": output_id}), False
            if status == "completed":
                self._in_flight_outputs.pop(output_id, None)
                ok = self.session.action.complete_speech_output(output_id, interrupted=False)
                return _reply({"type": "ack", "ok": ok, "output_id": output_id}), False
            if status == "interrupted":
                self._in_flight_outputs.pop(output_id, None)
                spoken_text = msg.get("spoken_text")
                ok = self.session.action.complete_speech_output(
                    output_id,
                    interrupted=True,
                    spoken_text=str(spoken_text) if spoken_text is not None else "",
                )
                return _reply({"type": "ack", "ok": ok, "output_id": output_id}), False
            if status == "failed":
                reason = str(msg.get("reason") or msg.get("error") or "外部通道发送失败").strip()
                copy_info = self.session.action.get_speech_copy_info(output_id)
                route = self._output_routes.get(output_id)
                raw_ch = str(msg.get("channel") or "").strip().lower()
                failed_ch = (
                    raw_ch
                    or (str(copy_info.get("channel") or "").strip().lower() if copy_info else "")
                    or (route[0] if route else "")
                    or self._in_flight_outputs.get(output_id, "")
                )
                recorded_focus = (
                    (str(copy_info.get("focus_id") or "").strip() if copy_info else "")
                    or (route[1] if route else "")
                )
                self._in_flight_outputs.pop(output_id, None)
                ok = self.session.action.fail_speech_output(output_id, reason)
                reply_to = self._focus_reply_map.get(recorded_focus, "") if recorded_focus else ""
                if bool(msg.get("emit_feedback", True)) and reply_to not in self._obstacle_signal_ids:
                    fb_text = (
                        f"（系统反馈）发往 {failed_ch} 的外显消息未送达：{reason}"
                        if failed_ch
                        else f"（系统反馈）外显消息未送达：{reason}"
                    )
                    obs_env = self.session.text_sensory.ingest(
                        fb_text,
                        stimulus_kind="system",
                        origin=failed_ch or None,
                        extra_payload={
                            "delivery_error": True,
                            "failed_output_id": output_id,
                            "failed_focus_id": recorded_focus or None,
                            "failed_channel": failed_ch or None,
                            "failure_reason": reason,
                        },
                    )
                    self._remember_id(self._obstacle_signal_ids, obs_env.signal_id)
                return _reply({"type": "ack", "ok": ok, "output_id": output_id}), False
            return _reply({"type": "ack", "ok": False, "error": f"未知 output_status: {status}"}), False

        return _reply({"type": "ack", "ok": False, "error": f"未知消息类型：{msg_type}"}), False

    async def handle_upgrade(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: Mapping[str, str],
    ) -> None:
        """Accept an upgraded HTTP connection and serve the shell until disconnected."""
        conn = WebSocketConnection(reader, writer, is_client=False)
        await conn.accept_handshake(headers)
        cli = _ShellClient(shell_id=f"shell-{uuid.uuid4().hex[:8]}", conn=conn)
        self._clients[cli.shell_id] = cli

        try:
            await conn.send_json(
                {
                    "type": "welcome",
                    "shell_id": cli.shell_id,
                    "session_id": self.session.state_snapshot().get("session_id"),
                    "profile_name": self.session.state_snapshot().get("profile_name"),
                    "online_channels": self.online_channels,
                }
            )
            while not conn.closed:
                try:
                    msg = await conn.recv_json()
                except json.JSONDecodeError:
                    await conn.send_json({"type": "ack", "ok": False, "error": "Invalid JSON frame"})
                    continue
                except WebSocketError as exc:
                    await conn.close(code=1002, reason=str(exc))
                    break
                if msg is None:
                    break
                resp, notify_channels = self._handle_message(cli, msg)
                await conn.send_json(resp)
                if notify_channels:
                    await self._broadcast_all(
                        {"type": "channels_updated", "online_channels": self.online_channels}
                    )
        finally:
            self._unregister_client(cli)
            await conn.close()

    async def close(self) -> None:
        self._unsub_action()
        self._unsub_trace()
        self._unsub_reset()
        for cli in list(self._clients.values()):
            await cli.conn.close(code=1001, reason="Server shutting down")
        self._clients.clear()
        self._by_channel.clear()
        self._in_flight_outputs.clear()
        self._sync_channels_to_session()
        for task in list(self._pending_tasks):
            task.cancel()
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)
            self._pending_tasks.clear()

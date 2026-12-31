"""Action subsystem claiming only VOLITION broadcasts (speech or async tool execution)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
import inspect
from typing import Any

from msub.contracts.clock import RuntimeContext
from msub.contracts.signals import BroadcastPacket, SignalKind
from msub.subsystems.base import BaseSubsystem

ToolHandler = Callable[[str, dict[str, Any]], Awaitable[str | None] | str | None]
ToolResultSink = Callable[[str, str, dict[str, Any]], None]


class ActionSubsystem(BaseSubsystem):
    """Executes overt VOLITION speech intents and async registered tools with efference copies."""

    def __init__(
        self,
        sink: Callable[[str, dict[str, Any]], None] | None = None,
        *,
        tool_result_sink: ToolResultSink | None = None,
        tools: Mapping[str, ToolHandler] | None = None,
        name: str = "action",
    ) -> None:
        super().__init__(name)
        self._sink = sink
        self._tool_result_sink = tool_result_sink
        self._tools: dict[str, ToolHandler] = {
            k.strip().lower(): v for k, v in (tools or {}).items() if str(k).strip()
        }
        self._out_seq: int = 0
        self._speech_copies: dict[str, str] = {}
        self._executed_volition_ids: OrderedDict[str, None] = OrderedDict()
        self.outputs: list[tuple[int, str, dict[str, Any]]] = []
        self.tool_calls: list[tuple[int, str, str, dict[str, Any]]] = []

    def set_sink(self, sink: Callable[[str, dict[str, Any]], None] | None) -> None:
        self._sink = sink

    def set_tool_result_sink(self, sink: ToolResultSink | None) -> None:
        self._tool_result_sink = sink

    def register_tool(self, name: str, handler: ToolHandler) -> None:
        clean = str(name).strip().lower()
        if not clean:
            raise ValueError("Tool name must be non-empty")
        self._tools[clean] = handler

    def _get_speech_copy_env(self, output_id: str) -> Any:
        sid = self._speech_copies.get(str(output_id or "").strip())
        if not sid:
            return None
        env = self._store.get(sid)
        if env is None:
            self._speech_copies.pop(output_id, None)
        return env

    def get_speech_copy_info(self, output_id: str) -> dict[str, Any] | None:
        """Read-only lookup of a live speech EFFERENCE_COPY payload (e.g. channel, focus_id)."""
        env = self._get_speech_copy_env(output_id)
        if env is None or not isinstance(env.payload, Mapping):
            return None
        return dict(env.payload)

    def hold_speech_output(
        self,
        output_id: str,
        *,
        in_flight_tau_p_ms: float = 30_000.0,
    ) -> bool:
        """Keep an in-flight speech EFFERENCE_COPY alive while an external shell is speaking."""
        env = self._get_speech_copy_env(output_id)
        if env is None:
            return False
        now = self.ctx.now_ms()
        elapsed = max(0, now - env.stage_onset_ms) if env.stage_onset_ms is not None else 0
        env.onset_ms = now
        env.tau_p_ms = max(float(in_flight_tau_p_ms), float(elapsed) + float(in_flight_tau_p_ms))
        new_payload = dict(env.payload) if isinstance(env.payload, Mapping) else {}
        new_payload["in_flight"] = True
        env.payload = new_payload
        self.ctx.notify_signal_changed()
        return True

    def complete_speech_output(
        self,
        output_id: str,
        *,
        interrupted: bool = False,
        spoken_text: str | None = None,
        post_tau_p_ms: float = 6000.0,
    ) -> bool:
        """Finalize (or escalate on barge-in) a speech EFFERENCE_COPY when playback ends."""
        clean_id = str(output_id or "").strip()
        env = self._get_speech_copy_env(clean_id)
        if env is None:
            return False
        now = self.ctx.now_ms()
        new_payload = dict(env.payload) if isinstance(env.payload, Mapping) else {}
        new_payload.pop("in_flight", None)
        self._speech_copies.pop(clean_id, None)
        if interrupted:
            actual = str(spoken_text or "").strip()
            new_payload["interrupted"] = True
            new_payload["spoken_text"] = actual
            new_payload["text"] = (
                f"（动作副本）说话中途被打断，仅说出：{actual}"
                if actual
                else "（动作副本）刚要开口即被打断（未发出声音）"
            )
            self._store.remove(env.signal_id)
            self.emit(
                SignalKind.EFFERENCE_COPY,
                new_payload,
                p0=0.85,
                u0=0.82,
                tau_p_ms=float(post_tau_p_ms),
                tau_r_ms=1000.0,
                kappa=0.0,
                anchor_id=None,
            )
            return True

        elapsed = max(0, now - env.stage_onset_ms) if env.stage_onset_ms is not None else 0
        env.onset_ms = now
        env.tau_p_ms = max(float(post_tau_p_ms), float(elapsed) + float(post_tau_p_ms))
        new_payload["delivered"] = True
        env.payload = new_payload
        self.ctx.notify_signal_changed()
        return True

    def fail_speech_output(
        self,
        output_id: str,
        reason: str,
        *,
        post_tau_p_ms: float = 6000.0,
    ) -> bool:
        """Escalate a blocked/undelivered speech EFFERENCE_COPY as an urgent root pulse."""
        clean_id = str(output_id or "").strip()
        env = self._get_speech_copy_env(clean_id)
        if env is None:
            return False
        new_payload = dict(env.payload) if isinstance(env.payload, Mapping) else {}
        new_payload.pop("in_flight", None)
        new_payload["failed"] = True
        new_payload["failure_reason"] = str(reason)
        ch = str(new_payload.get("channel") or "").strip()
        new_payload["text"] = (
            f"（动作副本）向[{ch}]外显发送受阻：{reason}"
            if ch
            else f"（动作副本）外显发送受阻：{reason}"
        )
        self._speech_copies.pop(clean_id, None)
        self._store.remove(env.signal_id)
        self.emit(
            SignalKind.EFFERENCE_COPY,
            new_payload,
            p0=0.85,
            u0=0.82,
            tau_p_ms=float(post_tau_p_ms),
            tau_r_ms=1000.0,
            kappa=0.0,
            anchor_id=None,
        )
        return True

    def on_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        focus = packet.focus
        if focus.kind != SignalKind.VOLITION:
            return

        text = str(focus.payload.get("text", "")).strip()
        meta: dict[str, Any] = {"focus_id": focus.signal_id, "broadcast_id": packet.broadcast_id}
        tool_name = str(focus.payload.get("tool") or "").strip().lower()

        if tool_name:
            self.tool_calls.append((packet.timestamp_ms, tool_name, text, meta))
            if self._sink is not None:
                self._sink(text, {**meta, "tool": tool_name})

            copy_text = (
                f"（动作副本）正在调用工具[{tool_name}]：{text}"
                if text
                else f"（动作副本）正在调用工具[{tool_name}]"
            )
            payload: dict[str, Any] = {
                "text": copy_text,
                "tool": tool_name,
                "tool_input": text,
                "focus_id": focus.signal_id,
            }

            copy_env = self.emit(
                SignalKind.EFFERENCE_COPY,
                payload,
                p0=0.85,
                u0=0.0,
                tau_p_ms=30_000.0,
                tau_r_ms=1000.0,
                kappa=0.0,
                anchor_id=focus.signal_id,
            )

            handler = self._tools.get(tool_name)

            async def _run_tool() -> None:
                out_text = ""
                try:
                    if handler is None:
                        out_text = f"未注册的工具：{tool_name}"
                    else:
                        try:
                            res = handler(text, dict(meta))
                            if inspect.isawaitable(res):
                                res = await res
                            out_text = "" if res is None else str(res).strip()
                        except Exception as exc:
                            out_text = f"工具[{tool_name}]执行异常：{type(exc).__name__}: {exc}"
                finally:
                    removed = self._store.remove(copy_env.signal_id)
                    if out_text and self._tool_result_sink is not None:
                        self._tool_result_sink(tool_name, out_text, dict(meta))
                    if removed is not None:
                        ctx.notify_signal_changed()

            ctx.spawn(_run_tool())
            return

        # Two-stage volition brake window (Free Won't): wait until the second threshold crossing.
        if focus.is_unclosed and focus.fired_count < 2:
            return
        if focus.signal_id in self._executed_volition_ids:
            return
        self._executed_volition_ids[focus.signal_id] = None
        while len(self._executed_volition_ids) > 512:
            self._executed_volition_ids.popitem(last=False)

        self._out_seq += 1
        output_id = f"out:{self._out_seq}"
        channel = str(focus.payload.get("channel") or "").strip().lower() or None
        emotion = str(focus.payload.get("emotion") or "").strip().lower() or None
        reply_to = str(focus.payload.get("reply_to") or "").strip()

        meta["output_id"] = output_id
        if channel is not None:
            meta["channel"] = channel
        if emotion is not None:
            meta["emotion"] = emotion
        if reply_to:
            meta["reply_to"] = reply_to

        copy_text = (
            f"（动作副本）正在向[{channel}]说出：{text}"
            if channel
            else f"（动作副本）正在说出：{text}"
        )
        payload = {
            "text": copy_text,
            "spoken_text": text,
            "focus_id": focus.signal_id,
            "output_id": output_id,
        }
        if channel is not None:
            payload["channel"] = channel
        if emotion is not None:
            payload["emotion"] = emotion

        copy_env = self.emit(
            SignalKind.EFFERENCE_COPY,
            payload,
            p0=0.85,
            u0=0.0,
            tau_p_ms=6000.0,
            tau_r_ms=1000.0,
            kappa=0.0,
            anchor_id=focus.signal_id,
        )

        # Prune stale speech copy mappings before registering the new output_id.
        stale_keys = [oid for oid, sid in self._speech_copies.items() if self._store.get(sid) is None]
        for oid in stale_keys:
            self._speech_copies.pop(oid, None)
        self._speech_copies[output_id] = copy_env.signal_id

        self.outputs.append((packet.timestamp_ms, text, meta))
        if self._sink is not None:
            self._sink(text, meta)

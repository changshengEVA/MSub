"""Minimal interactive terminal shell for testing ShellGateway multi-shell routing."""
from __future__ import annotations

import asyncio
import sys
from typing import Any

from m_agent.shells.base import GatewayShellClient


class CliShell:
    """Reads lines from stdin and prints routed action_output/interrupt_output frames."""

    def __init__(
        self,
        gateway_url: str = "ws://127.0.0.1:8765/ws/shell",
        *,
        channel: str = "cli_local",
        description: str = "本地终端调试壳",
    ) -> None:
        self.channel = str(channel).strip().lower() or "cli_local"
        self._stop = asyncio.Event()
        self.gateway = GatewayShellClient(
            gateway_url,
            channels={self.channel: description},
            modalities=("text",),
            on_action_output=self._on_action_output,
            on_interrupt_output=self._on_interrupt_output,
        )

    async def _on_action_output(self, frame: dict[str, Any]) -> None:
        ch = frame.get("channel", self.channel)
        emo = frame.get("emotion")
        emo_part = f" [{emo}]" if emo else ""
        print(f"\n<{ch}{emo_part}> {frame.get('text', '')}", flush=True)

    async def _on_interrupt_output(self, frame: dict[str, Any]) -> None:
        print(f"\n[interrupt {frame.get('output_id')}] {frame.get('reason', '')}", flush=True)

    async def _stdin_loop(self) -> None:
        await self.gateway.connected_event.wait()
        print(f"已连上终端壳 [{self.channel}]，输入内容回车发送，输入 /quit 退出。", flush=True)
        while not self._stop.is_set():
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                self._stop.set()
                break
            text = line.strip()
            if not text:
                continue
            if text in ("/quit", "/exit"):
                self._stop.set()
                break
            ok = await self.gateway.send_sensory(
                {
                    "modality": "text",
                    "stimulus_kind": "dialog",
                    "origin": self.channel,
                    "text": text,
                }
            )
            if not ok:
                print("[cli] 当前未连上大脑网关，消息未发送。", flush=True)

    async def run_forever(self) -> None:
        gw_task = asyncio.create_task(self.gateway.run_forever())
        in_task = asyncio.create_task(self._stdin_loop())
        try:
            await self._stop.wait()
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            self._stop.set()
            in_task.cancel()
            gw_task.cancel()
            await asyncio.gather(in_task, gw_task, return_exceptions=True)
            await self.gateway.close()
